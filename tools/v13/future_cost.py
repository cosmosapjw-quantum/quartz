"""Development replay of original P2 A1, with physical row and identity counts."""

import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack, closing
from .dev_replay import DEV, digest, require

MODEL = "08e179a2aef68675299498f1bb4a1a81bb400a59a4d490727a818bfc421063f0"
BINARY = "718214d0ec5c37f7ef096e78c397ea3b7a67caaffd39948ffd6887d530ecf6ed"
ARMS = ("C3LI@64", "A1@32")
ANCHOR = "A1@64"


def openings():
    from scripts.p2 import p2bench as p

    rows = [x for x in p.opening_bank() if x["split"] == "dev"]
    require(len(rows) == 106, "dev")
    return sorted(rows, key=lambda r: r["sha"])[:24]


def tally(keys):
    require(all(isinstance(k, bytes) for k in keys), "keys")
    n = len(set(keys))
    return dict(seen=len(keys), unique=n, duplicate=len(keys) - n)


def record(side):
    keys = []

    def inspect(module, args):
        require(not module.training and len(args) == 1, "single eval input")
        x = args[0].detach().cpu().contiguous().numpy()
        head = repr((x.dtype.str, x.shape[1:])).encode()
        keys.extend(head + r.tobytes() for r in x)

    side.client.model.register_forward_pre_hook(inspect)
    move = side.move

    def wrapped(*args, **kwargs):
        keys.clear()
        row = move(*args, **kwargs)
        row.update(tally(keys))
        require(
            not row.get("server_restart") and row["ec"] == row["rows"] == row["seen"],
            "receipt",
        )
        return row

    side.move = wrapped
    return side


def run(path):
    from scripts.p2 import p2bench as p
    import torch

    torch.set_num_threads(1)
    model = Path(os.environ["XMODEL"])
    require(
        digest(model) == MODEL and digest(Path(p.RUST_BINARY)) == BINARY, "identity"
    )
    require(
        os.environ["QUARTZ_DISABLE_NN_CACHE"] == "1"
        and os.environ["QUARTZ_NO_COMPILE"] == "1",
        "cache",
    )
    p.MODELS["X1"] = (str(model), MODEL)
    path.mkdir(exist_ok=False)
    ops = openings()
    with ExitStack() as stack:
        sides = {
            k: record(stack.enter_context(closing(p.Side(k, "X1"))))
            for k in (*ARMS, ANCHOR)
        }
        manifests = {k: v.manifest_hash for k, v in sides.items()}
        info = dict(
            **DEV,
            source=digest(Path(__file__)),
            model=MODEL,
            binary=BINARY,
            torch=torch.__version__,
            runner=digest(Path(p.__file__)),
            design=digest(path.parent / "design.txt"),
            manifests=manifests,
            openings=ops,
        )
        (path / "provenance.json").write_text(json.dumps(info, indent=2) + "\n")
        print(manifests)
        with (path / "games.jsonl").open("x") as log:
            for i, o in enumerate(ops):
                for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                    for black in (bool(i % 2), not bool(i % 2)):
                        score, moves = p.play(
                            {"X": sides[arm], "Y": sides[ANCHOR]}, o, black
                        )
                        game = dict(
                            opening=o["opening_id"],
                            arm=arm,
                            black=black,
                            score=score,
                            moves=moves,
                        )
                        print(json.dumps(game, allow_nan=False), file=log, flush=True)
                        require(not any(r.get("illegal") for r in moves), "illegal")
                print(i + 1, o["opening_id"])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
