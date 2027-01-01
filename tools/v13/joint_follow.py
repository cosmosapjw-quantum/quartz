"""Hold fixed the other Reader after the first move, with common ply seeds."""

import gzip
import gc
import json
from contextlib import closing
from pathlib import Path
import os
import sys
from . import (
    joint_wall as w,
    joint_panel as p,
    future_follow as prev,
    future_search as s,
)
from .dev_replay import DEV, digest, require


def unique(x, rows):
    keys = [(r["arm"], r["phase"]) for r in rows]
    require(
        len(keys) == len(set(keys))
        and set(keys) == {(a, h) for a in w.ARMS for h in (0, 1)},
        "condition",
    )
    require(
        all(
            r["seed"] == x["seed"] and r["i"] == x["i"] and r["action"] in x["legal"]
            for r in rows
        ),
        "action",
    )
    return sorted({r["action"] for r in rows})


def trace(panel, model, lane):
    manifest = json.loads((p.REPORT / "WALL.json").read_text())
    name = f"{panel}-{model}-{lane}.jsonl.gz"
    path = p.ROOT / "wall/run" / name
    require(
        manifest["source"] == digest(Path(w.__file__))
        and manifest["logs"][name]["raw"] == digest(path)
        and manifest["logs"][name]["count"] == 2 * len(w.ARMS) * p.N,
        "wall inputs",
    )
    with gzip.open(path, "rt") as f:
        raw = list(map(json.loads, f))
    require(
        len(raw) == 2 * len(w.ARMS) * p.N and all(0 <= r["i"] < p.N for r in raw),
        "count",
    )
    return raw


def run(dest):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .dev_learning import PlanesEncoder

    dev = s.device()
    require(not s.HOST and torch.cuda.is_available(), "GPU")
    torch.set_num_threads(1)
    base = Path(os.environ["BIN"])
    inv = s.d.load_assets()
    meta = json.loads((p.REPORT / "WALL.json").read_text())
    require(
        digest(base) == s.BASE == meta["binary"]
        and meta["device"] == dev
        and meta["panels"] == [digest(m.REPORT / "PANEL.json") for m in (p.old, p)],
        "build",
    )
    data = [p.old.load(), p.load()]
    result = dict(
        **DEV,
        source=digest(Path(__file__)),
        rollout=digest(Path(prev.__file__)),
        wall=digest(p.REPORT / "WALL.json"),
        device=dev,
        binary=s.BASE,
        files={},
    )
    dest.mkdir()
    with closing(PlanesEncoder(s.d.BIN)) as enc:
        for model, other in zip(p.MODELS, p.MODELS[::-1], strict=True):
            shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[other])
            for k in p.LANES:
                with closing(s.session(k, other, shared, inv, base, base)) as sess:
                    sess.ref_gs.worker = s.Meter(sess.ref_gs.worker)
                    for tag, panel in zip(w.PANELS, data, strict=True):
                        raw = trace(tag, model, k)
                        group = [[] for _ in range(p.N)]
                        for r in raw:
                            group[r["i"]].append(r)
                        games = turns = 0
                        name = f"{tag}-{model}-{k}.jsonl.gz"
                        path = dest / name
                        with gzip.open(path, "xt") as f:
                            for x, obs in zip(panel[k], group, strict=True):
                                for first in unique(x, obs):
                                    play = prev.rollout(sess, enc, k, x, first)
                                    games += 1
                                    turns += len(play["turns"])
                                    f.write(s.d.encode(play) + "\n")
                        result["files"][name] = dict(
                            other=other,
                            checkpoint=sess.ckpt_sha,
                            observer=sess.obs_sha,
                            raw=digest(path),
                            games=games,
                            turns=turns,
                        )
                        print(name, games, turns, flush=True)
                del sess
                gc.collect()
            del shared
    result["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "FOLLOW.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
