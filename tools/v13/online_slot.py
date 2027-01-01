"""Reuse existing Stage-0 capacity. Measure child-key preservation and depth-two hits."""

from collections import Counter
from contextlib import closing, ExitStack
import json
import os
from pathlib import Path
import sys

from . import paid_retest as r
from .paid_leaf import d, t, LANES, MODELS, Trace, require, BASE
from .dev_replay import digest, DEV

AREA = d.OUT / "online01/slot"
PROTOCOL = "64823f4472d64386321d0e908f3fbe86b5a19896ed8132c76ecef0aada0aa371"
MODES = ("none", "random", "coverage")
HORIZONS = {"short": 3, "long": 10}


def charge(row, tag):
    w = row["work"]
    n = w["real_rows"]
    require(
        1 <= n <= 12
        and w["slots"] == (12 if n > 1 else 1)
        and w["requests"] == [n]
        and w["graphs"] == [[n, w["slots"]]]
        and not w["uniform_rows"]
        and len(row["keys"]) == 1
        and len(row["keys"][0]) == n
        and row["actual"]["gpu_blocks"] == 1
        and row["actual"]["sims_total"] in (16, 16 * HORIZONS[tag]),
        "charged work",
    )
    return n


def audit_pick(z, base):
    pool, picks, hits = z["pool"], z["picks"], z["hits"]
    m = len(pool)
    require(1 <= base <= 12 and z["mode"] in MODES, "capacity")
    require(
        len(picks) == len(hits) == (min(12 - base, m) if base > 1 else 0)
        and len(set(picks)) == len(picks)
        and all(isinstance(j, int) and 0 <= j < m for j in picks)
        and all(isinstance(h, int) and h >= 0 for h in hits),
        "allocation",
    )
    require(
        len(set((p, c) for p, c, _ in pool)) == m and all(d > 0 for _, _, d in pool),
        "duplicates",
    )
    if z["mode"] == "none":
        require(not pool, "additional baseline rows")
    if z["mode"] == "coverage":
        remain = set(range(m))
        counts = Counter()
        for j in picks:

            def price(i):
                return pool[i][2] * (1 + counts[pool[i][0]])

            require(price(j) == min(map(price, remain)), "greedy order")
            counts[pool[j][0]] += 1
            remain.remove(j)


def inputs(lane):
    i = 0
    for z in map(json.loads, r.PANEL.read_text().splitlines()):
        if z["lane"] == lane:
            yield dict(
                i=i,
                seed=5401000 + 1000 * LANES.index(lane) + i,
                moves=z["moves"],
                legal=z["legal"],
            )
            i += 1
    require(i == 256, "panel")


def play(sess, rc, lane, x, tag):
    srv, gs = (sess.rc_srv, sess.rc_gs) if rc else (sess.ref_srv, sess.ref_gs)
    sess._reset_game(srv)
    req = d.request(lane, x["moves"], d.A, x["seed"], True, "virtual")
    req["virtual_clock_blocks"] = HORIZONS[tag]
    got = t.measure(srv, gs, req)
    z = got["response"]
    require(
        z["evaluator_sha256"] == sess.ckpt_sha
        and z["observer_sha256"] == sess.obs_sha
        and z["clock"] == "virtual"
        and z["controller_mode"] == d.A
        and z["chosen_idx"] in x["legal"],
        "identity",
    )
    ans = dict(
        actual={f: z[f] for f in t.FIELDS},
        keys=gs.worker.extra["keys"],
        work=got["work"],
        rtt=got["rtt_ns"],
        timing=gs.worker.extra["timing"],
    )
    charge(ans, tag)
    return ans


def record(dest, exe):
    import torch
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession

    torch.set_num_threads(1)
    require(
        digest(r.PANEL) == r.PIN and digest(AREA / "protocol.txt") == PROTOCOL,
        "protocol",
    )
    inv = d.load_assets()
    info = dict(
        **DEV,
        panel=r.PIN,
        source=digest(Path(__file__)),
        patch=digest(Path(__file__).with_suffix(".patch")),
        protocol=PROTOCOL,
        binary=digest(exe),
        baseline=BASE,
        device=torch.cuda.get_device_name(),
        models={},
    )
    dest.mkdir()
    for model in MODELS:
        cp = d.MODELS[model]
        shared = load_checkpoint_file(d.ASSETS / "models" / cp)
        lanes = {}
        for lane in LANES:
            obs = "obs_lofgo_no_" + d.GAMES[lane] + "_plastic_ctm.bin"
            log = dest / (model + "-" + lane + ".jsonl")
            trace = dest / (model + "-" + lane + "-trace.jsonl")

            def env(mode):
                return dict(QUARTZ_SLOT_MODE=mode, QUARTZ_SLOT_LOG=str(trace))

            with ExitStack() as stack, log.open("x") as f:

                def build(a, b, weights=shared):
                    sess = stack.enter_context(
                        closing(
                            PairedArenaSession(
                                lane=lane,
                                rc_bin=exe,
                                ref_bin=exe,
                                ref_protocol="v13",
                                ckpt_path=d.ASSETS / "models" / cp,
                                obs_path=d.ASSETS / "observers" / obs,
                                shared_model=weights,
                                warmup_requests=0,
                                rc_env=env(a),
                                ref_env=env(b),
                            )
                        )
                    )
                    require(
                        sess.ckpt_sha == inv["models"][cp]
                        and sess.obs_sha == inv["observers"][obs],
                        "weights",
                    )
                    for gs in (sess.rc_gs, sess.ref_gs):
                        gs.worker = Trace(gs.worker)
                    return sess

                empty = build("none", "none")
                pair = (
                    build("coverage", "random")
                    if LANES.index(lane) % 2 == 0
                    else build("random", "coverage")
                )
                for x in inputs(lane):
                    i = x["i"]
                    order = MODES[i % 3 :] + MODES[: i % 3]
                    if (i // 3) % 2:
                        order = order[::-1]
                    tags = ("short", "long") if i % 2 else ("long", "short")
                    for tag in tags:
                        for mode in order:
                            sess = empty if mode == "none" else pair
                            rc = (
                                (i % 2 == 0)
                                if mode == "none"
                                else (
                                    (mode == "coverage") == (LANES.index(lane) % 2 == 0)
                                )
                            )
                            z = play(sess, rc, lane, x, tag)
                            t.log(f, dict(i=i, seed=x["seed"], mode=mode, tag=tag, **z))
            require(len(trace.read_text().splitlines()) == 1536, "trace count")
            lanes[lane] = dict(
                raw=digest(log), trace=digest(trace), observer=inv["observers"][obs]
            )
            print(model, lane, flush=True)
            del sess, empty, pair
        info["models"][model] = dict(checkpoint=inv["models"][cp], lanes=lanes)
        del shared
    info["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    binary = Path(os.environ["B2"]) / "onlineslot/target/release/mcts_demo"
    require(digest(binary) == (AREA / "build.sha").read_text().split()[0], "binary")
    record(Path(sys.argv[1]), binary)
