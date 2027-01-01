"""Post hoc cross-game four-ply refutation. No retrospective change to timing."""

from collections import Counter
from contextlib import closing
import gc
import gzip
import json
from pathlib import Path
import os
import subprocess
import time
from . import (
    joint_panel as p,
    joint_wall as w,
    joint_follow as f,
    future_cost_replay as alt,
    future_search as s,
)
from .dev_replay import digest, require, DEV


def propose(first, legal, visits, refuted):
    v = dict(visits)
    require(
        first in legal
        and len(v) == len(visits)
        and set(v) <= set(legal)
        and all(0 <= x <= 1 for x in v.values()),
        "visit",
    )
    tested = []
    for action in [first] + sorted(
        set(legal) - {first}, key=lambda a: (-v.get(a, 0), a)
    ):
        tested.append(action)
        if not refuted(action):
            return action, tested
    return first, tested


def independent(lane, moves, player):
    opts, route = alt.options(lane, moves)
    own = set(route[len(route) % 2 :: 2])
    if any(alt.won(own | {z}, z, player, lane == "hex5") for z in opts.values()):
        return True
    return any(
        lo == 1
        for _, lo, _ in alt.bounds(
            lane, dict(moves=moves, legal=list(opts), player=player)
        )
    )


def replay(proc, lane, x, r):
    first = r["action"]
    evidence = []

    def test(a):
        print(lane, *x["moves"], a, file=proc.stdin, flush=True)
        who, n, ns, bounds = json.loads(proc.stdout.readline())
        require(who == -x["player"] and bounds and n > 0, "turn")
        evidence.append(dict(a=a, n=n, bounds=bounds))
        return max(lo for _, lo, _ in bounds) == 1

    t = time.monotonic_ns()
    changed, probes = propose(
        first, x["legal"], r["call"]["response"]["visit_probs"], test
    )
    dt = time.monotonic_ns() - t
    require([e["a"] for e in evidence] == probes, "probes")
    if changed != first:
        require(not lane.startswith("othello"), "independent verifier required")
        for a in (first, changed):
            require(
                independent(lane, x["moves"] + [a], -x["player"]) == (a == first),
                "counterplay",
            )
    return dict(
        i=x["i"],
        phase=r["phase"],
        first=first,
        chosen=changed,
        probes=evidence,
        cost_ns=dt,
    )


def generate():
    dest = p.ROOT / "extension"
    proof = p.old.ROOT / "cost/proof1/future_cost_gate"
    require(
        digest(proof) == json.loads((p.REPORT / "WALL.json").read_text())["proof"],
        "proof",
    )
    summary = dict(
        **DEV,
        source=digest(Path(__file__)),
        protocol=digest(p.REPORT / "EXTENSION_PROTOCOL.md"),
        wall=digest(p.REPORT / "WALL.json"),
        files={},
    )
    with subprocess.Popen(
        [str(proof)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for tag, table in zip(w.PANELS, [p.old.load(), p.load()], strict=True):
                for model in p.MODELS:
                    for lane, cases in table.items():
                        name = f"{tag}-{model}-{lane}.jsonl.gz"
                        raw = f.trace(tag, model, lane)
                        path = dest / name
                        with gzip.open(path, "xt") as out:
                            for r in raw:
                                if r["arm"] == "joint" and r["call"] is not None:
                                    result = replay(proc, lane, cases[r["i"]], r)
                                    out.write(json.dumps(result) + "\n")
                        summary["files"][name] = digest(path)
                        print(name, flush=True)
        finally:
            proc.stdin.close()
    require(proc.returncode == 0, "exit")
    (dest / "PRE.json").write_text(json.dumps(summary, indent=2) + "\n")


def evaluate():
    import torch
    from .worker_v13 import load_checkpoint_file
    from .dev_learning import PlanesEncoder

    dest = p.ROOT / "extension"
    summary = json.loads((dest / "PRE.json").read_text())
    require(
        summary["source"] == digest(Path(__file__))
        and summary["wall"] == digest(p.REPORT / "WALL.json"),
        "fixed",
    )
    suffix = json.loads((p.REPORT / "FOLLOW.json").read_text())
    summary.update(
        follow=digest(p.REPORT / "FOLLOW.json"), device=s.device(), results={}, new={}
    )
    torch.set_num_threads(1)
    base = Path(os.environ["BIN"])
    inv = s.d.load_assets()
    panels = [p.old.load(), p.load()]
    require(
        not s.HOST
        and torch.cuda.is_available()
        and digest(base) == s.BASE
        and summary["device"] == suffix["device"],
        "GPU",
    )
    with closing(PlanesEncoder(p.BIN)) as enc:
        for model, other in zip(p.MODELS, p.MODELS[::-1], strict=True):
            shared = load_checkpoint_file(s.d.ASSETS / "models" / s.d.MODELS[other])
            for lane in p.LANES:
                with closing(s.session(lane, other, shared, inv, base, base)) as sess:
                    sess.ref_gs.worker = s.Meter(sess.ref_gs.worker)
                    for tag, panel in zip(w.PANELS, panels, strict=True):
                        name = f"{tag}-{model}-{lane}.jsonl.gz"
                        history = p.ROOT / "follow/run" / name
                        require(
                            digest(history) == suffix["files"][name]["raw"]
                            and digest(dest / name) == summary["files"][name]
                            and suffix["files"][name]["checkpoint"] == sess.ckpt_sha,
                            "identity",
                        )
                        with gzip.open(history, "rt") as src:
                            scores = {
                                (g["i"], g["first"]): g["winner"]
                                for g in map(json.loads, src)
                            }
                        byphase = [Counter(), Counter()]
                        new = dest / ("additional-" + name)
                        with (
                            gzip.open(dest / name, "rt") as src,
                            gzip.open(new, "xt") as log,
                        ):
                            for r in map(json.loads, src):
                                x = panel[lane][r["i"]]
                                a, b = r["first"], r["chosen"]
                                key = (r["i"], b)
                                c = byphase[r["phase"]]
                                if key not in scores:
                                    play = f.prev.rollout(sess, enc, lane, x, b)
                                    path = x["moves"] + [b]
                                    for z in play["turns"]:
                                        pos = enc.read(lane, path)
                                        require(
                                            z[2] in pos["legal"]
                                            and pos["player"] == z[1],
                                            "legal",
                                        )
                                        path.append(z[2])
                                    pos = enc.read(lane, path)
                                    require(
                                        pos["finished"]
                                        and pos["outcome_p1"] == play["winner"],
                                        "terminal",
                                    )
                                    scores[key] = play["winner"]
                                    c.update(extra=1, turns=len(play["turns"]))
                                    log.write(json.dumps(play) + "\n")
                                delta = (
                                    x["player"] * (scores[key] - scores[r["i"], a]) / 2
                                )
                                c.update(
                                    n=1,
                                    probes=len(r["probes"]),
                                    refuted=int(
                                        max(lo for _, lo, _ in r["probes"][0]["bounds"])
                                        == 1
                                    ),
                                    nodes=sum(z["n"] for z in r["probes"]),
                                    ns=r["cost_ns"],
                                    changed=int(a != b),
                                    gain=int(delta > 0),
                                    loss=int(delta < 0),
                                    net=delta,
                                )
                        summary["results"][name] = byphase
                        summary["new"][name] = digest(new)
                        print(name, flush=True)
                del sess
                gc.collect()
            del shared
    (dest / "EXTENSION.json").write_text(json.dumps(summary, indent=2) + "\n")
