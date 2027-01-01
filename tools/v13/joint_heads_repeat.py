"""Run one complete deterministic intervention twice in separate CUDA processes."""

import json
import os
from pathlib import Path
import sys
from . import joint_heads as h
from .dev_replay import DEV, digest, require


def run(key):
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "fixed workspace")
    import torch

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    require(key in ("repeat1", "repeat2"), "replication")
    h.run(h.ROOT / key)


def compare():
    import torch

    records = [
        json.loads((h.ROOT / d / "TRAIN.json").read_text())
        for d in ("fit", "repeat1", "repeat2")
    ]
    first, left, right = records
    for d in records:
        require(
            d["source"] == digest(Path(h.__file__))
            and d["training"] == first["training"]
            and d["test"] == first["test"]
            and d["labels"] == first["labels"]
            and d["panel"] == first["panel"]
            and len(d["fits"]) == 12,
            "inputs",
        )
    checked = []
    for a, b, c in zip(*(r["fits"] for r in records), strict=True):
        require(
            all(
                a[k] == b[k] == c[k]
                for k in ("seed", "treatment", "initial", "order", "loss_hash", "steps")
            ),
            "unmatched",
        )
        name = f"{a['seed']}-{a['treatment']}"
        models = []
        for folder, row in zip(("repeat1", "repeat2"), (b, c), strict=True):
            path = h.ROOT / folder / f"{name}.pt"
            require(
                digest(path) == row["checkpoint"]
                and digest(path.with_suffix(".scores")) == row["prediction"],
                "saved",
            )
            models.append(
                torch.load(path, weights_only=True, map_location="cpu")[
                    "model_state_dict"
                ]
            )
        lstate, rstate = models
        same = lstate.keys() == rstate.keys() and all(
            torch.equal(v, rstate[k]) for k, v in lstate.items()
        )
        checked.append(
            dict(
                model=name,
                tensors=len(lstate),
                equal=same,
                equal_scores=b["prediction"] == c["prediction"],
                equal_original=b["prediction"] == a["prediction"],
            )
        )
    return dict(
        **DEV,
        source=digest(Path(__file__)),
        checks=checked,
        inputs=[
            digest(h.ROOT / d / "TRAIN.json") for d in ("fit", "repeat1", "repeat2")
        ],
        effects=left["effects"],
        repeat_effects=right["effects"],
    )


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        print(json.dumps(compare(), indent=2))
    else:
        run(sys.argv[1])
