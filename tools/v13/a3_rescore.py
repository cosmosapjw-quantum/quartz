"""Re-evaluate fixed alpha.2 OO and alpha.3 checkpoints with the real root ply.

The historical encoder supplies the board, player and legal actions without ply.
Reconstruct it from the entire move history, counting forced passes. Validate the
corrected features against the deployed host packer before any model is scored.
"""

from contextlib import closing
import json
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from .dev_replay import BINARY, BIN, DEV, OUT, digest, encode, fingerprint, require

OLD = OUT / "alpha02/learn/fit"
ROOT = OUT / "alpha03"
FIT = ROOT / "model/fit"
KEPT = "7927793c743d4da6693d3cecb6c2d0f0e68be83d12297756b7e9a96f545c825e"
TRAIN = "9d2706892420a9a421e23d12648eb12332ca341682887dde6a8bc9897e5a8483"
MODES = ("OO", "CC", "PR", "TR")


def restore(row, state):
    """Align labels to the engine's order independently of the oracle's order."""
    moves = row["moves"]
    ply = len(moves)
    labels = dict(zip(row["legal"], row["values"], strict=True))
    require(
        state["lane"] == row["lane"]
        and state.get("ply", ply) == ply
        and ply > 0
        and state["player"] == row["player"] == (-1) ** ply
        and not state["finished"]
        and len(row["legal"]) == len(labels) == len(state["legal"])
        and set(state["legal"]) == labels.keys()
        and set(labels.values()) <= {-1, 0, 1},
        "held-out state mismatch",
    )
    return dict(state, ply=ply), [labels[a] for a in state["legal"]]


def check_packer(lane, rows, arrays, opening, shape, meta, pack):
    """Exercise the actual host packer, replacing only its device transfer."""
    import numpy as np

    action = ("A_src", "A_dst", "A_type", "M")
    view = {
        k: np.zeros_like(v)
        if k in action
        else np.broadcast_to(opening[k], v.shape).copy()
        for k, v in arrays.items()
    }
    n = shape[0] * shape[1]
    dummy = SimpleNamespace(
        view=view,
        lane=lane,
        n=n,
        ch=len(rows[0]["planes"]) // n,
        L=arrays["M"].shape[1],
        meta=meta,
        dev={"E": shape},
        cpu={},
    )
    pack(dummy, rows, True)
    for key, x in arrays.items():
        require(np.array_equal(x, view[key]), "worker mismatch " + lane + "/" + key)
    expected = np.asarray([r["ply"] / meta["max_ply"] for r in rows], dtype=np.float32)
    require(
        np.array_equal(expected, arrays["G"][:, 1]) and np.all(expected > 0),
        "ply feature",
    )


def prepare(learn, ids, panel):
    from worker170 import GraphTier, Q
    import torch

    records = list(map(json.loads, panel.read_text().splitlines()))
    require(
        fingerprint(ids) == KEPT
        and sorted(i for seq in ids.values() for i in seq) == list(range(1280))
        and len(records) == 1280,
        "selection",
    )
    batches = {}
    evidence = {}
    with closing(learn.PlanesEncoder(BIN)) as enc:
        for lane, index in ids.items():
            rows = []
            labels = []
            for i in index:
                r = records[i]
                require(lane == r["lane"], "lane")
                state, y = restore(r, enc.read(lane, r["moves"]))
                rows.append(state)
                labels.append(y)
            b = learn.build_batch(rows)
            seed = learn.build_batch([dict(enc.read(lane, []), ply=0)])

            def host(batch):
                return {k: t.cpu().numpy() for k, t in batch.items() if k != "E"}

            require(
                "z" not in b and "pi" not in b and b["G"].device.type == "cuda", "batch"
            )
            check_packer(
                lane,
                rows,
                host(b),
                host(seed),
                b["E"],
                Q.LANE_META[lane],
                GraphTier.pack_and_copy,
            )
            legacy = dict(b, G=b["G"].clone())
            legacy["G"][:, 1] = 0
            require(
                torch.count_nonzero(legacy["G"] - b["G"]).item() == len(rows),
                "single change",
            )
            batches[lane] = (legacy, b, labels)
            evidence[lane] = dict(
                index=index,
                ply=[r["ply"] for r in rows],
                legal=[r["legal"] for r in rows],
                phase=b["G"][:, 1].tolist(),
            )
    return batches, evidence


def score(net, batches, phase):
    from . import paid_train
    import torch

    scores = {}
    traces = {}
    for lane, block in batches.items():
        b, labels = block[phase], block[2]
        logits, v, *_ = net(b)
        probs = logits.masked_fill(~b["M"], -torch.inf).softmax(1).tolist()
        p = [x[: len(y)] for x, y in zip(probs, labels, strict=True)]
        pred = v.tolist()
        scores[lane] = paid_train.score(labels, p, pred)
        traces[lane] = dict(p=p, v=pred, y=labels)
    return paid_train.aggregate(scores), traces


def main():
    import torch
    from . import dev_learning as learn, online_verify as oracle, paid_train
    from .a3_confirm import PANEL

    require(
        torch.cuda.is_available()
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
        "deterministic CUDA required",
    )
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dst = ROOT / "rescore"
    dst.mkdir(exist_ok=True)
    require(not (dst / "RESCORE.json").exists(), "already recorded")
    prior = OLD / "TRAIN.json"
    model = FIT / "MODEL.json"
    old = json.loads(prior.read_text())
    current = json.loads(model.read_text())
    ids = json.loads((FIT / "kept.json").read_text())
    require(
        digest(BIN) == BINARY
        and digest(prior) == TRAIN
        and digest(oracle.PANEL) == oracle.PIN == old["panel"]
        and old["heldout"] == current["heldout"]
        and current["panel"] == PANEL
        and ids == json.loads((OLD / "kept.json").read_text()),
        "input identity",
    )
    with torch.inference_mode():
        batches, metadata = prepare(learn, ids, oracle.PANEL)
        inputs = dst / "inputs.json"
        inputs.write_text(encode(metadata))
        output = dict(
            **DEV,
            source=digest(Path(__file__)),
            model=digest(model),
            prior=TRAIN,
            panel=oracle.PIN,
            encoder=BINARY,
            kept=KEPT,
            inputs=digest(inputs),
            n=1280,
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            fits=[],
        )
        for seed in paid_train.SEEDS:
            for m in MODES:
                folder, manifest = (OLD, old) if m == "OO" else (FIT, current)
                (r,) = (
                    x
                    for x in manifest["fits"]
                    if (x["seed"], x["treatment"]) == (seed, m)
                )
                pt = folder / f"{seed}-{m}.pt"
                baseline = pt.with_suffix(".scores")
                require(
                    digest(pt) == r["checkpoint"]
                    and digest(baseline) == r["prediction"],
                    "archive",
                )
                frozen = torch.load(pt, map_location="cpu", weights_only=True)
                require(
                    frozen["cfg"]
                    == dict(
                        mode="matched_mean",
                        use_se=True,
                        use_transformer=True,
                        seed=seed,
                        teacher_free=True,
                    ),
                    "checkpoint",
                )
                net = learn.ReaderV13()
                net.load_state_dict(frozen["model_state_dict"], strict=True)
                net.cuda().eval()
                legacy, zero = score(net, batches, 0)
                require(
                    legacy == r["exact"] and zero == json.loads(baseline.read_text()),
                    f"legacy replay {seed} {m}",
                )
                actual, trace = score(net, batches, 1)
                changes = sum(
                    p.index(max(p)) != q.index(max(q))
                    for k in trace
                    for p, q in zip(trace[k]["p"], zero[k]["p"], strict=True)
                )
                raw = dst / baseline.name
                raw.write_text(encode(trace))
                output["fits"].append(
                    dict(
                        seed=seed,
                        treatment=m,
                        checkpoint=r["checkpoint"],
                        zero_prediction=r["prediction"],
                        legacy=legacy,
                        exact=actual,
                        changed=changes,
                        prediction=digest(raw),
                    )
                )
                print(seed, m, changes, actual["macro"], flush=True)
                del net, frozen
    output["macro"] = {
        m: {
            field: {
                measure: mean(
                    r[field]["macro"][measure]
                    for r in output["fits"]
                    if r["treatment"] == m
                )
                for measure in ("regret", "soft", "mse")
            }
            for field in ("legacy", "exact")
        }
        for m in MODES
    }
    output["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    print(output["macro"], flush=True)
    (dst / "RESCORE.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
