"""Development GPU stream. One 8 ms request per arm and position, no future count in Rust."""

from contextlib import ExitStack, closing
from pathlib import Path
import json
import sys
import os
from . import paid_cpu as c, paid_retest as p, paid_memgpu as g, dev_replay as d
from .dev_equal import Meter
from .dev_replay import require, digest

MODES = ("U", "coin", "first", "native", "Uwall", "coinwall")
ORDERS = ("forward", "reverse")
CHECK = "f2097a75b5b212c4db39300c5d177ba0f06ccdc775420238c304902ef75ac489"
PATCH = Path(__file__).with_suffix(".patch")
ROOT = d.OUT / "online01/wall"
WARM = 2


def order(i, phase):
    modes = MODES if phase == 0 else MODES[::-1]
    return modes[i % len(modes) :] + modes[: i % len(modes)]


def panel():
    require(digest(p.PANEL) == p.PIN and c.LANES == tuple(p.p.LANES), "panel")
    all_rows = {k: [] for k in c.LANES}
    for r in map(json.loads, p.PANEL.read_text().splitlines()):
        all_rows[r["lane"]].append(r)
    require(all(len(t) == 256 for t in all_rows.values()), "cases")
    return all_rows


def query(k, i, moves):
    return d.request(k, moves, d.A, 5401000 + c.LANES.index(k) * 1000 + i, True, "wall")


def run(dest):
    from .arena_adapter import PairedArenaSession
    from .worker_v13 import load_checkpoint_file
    import torch

    torch.set_num_threads(1)
    exe = Path(os.environ["B2"]) / "onlinewall/target/release/mcts_demo"
    binary = (ROOT / "build.sha").read_text().split()[0]
    require(
        digest(exe) == binary
        and digest(ROOT / "protocol.txt") == CHECK
        and torch.cuda.is_available(),
        "identity",
    )
    require(
        not any(k.startswith(("QUARTZ", "Q170")) for k in os.environ),
        "unplanned override",
    )
    inv = d.load_assets()
    cases = panel()
    dest.mkdir()
    report = dict(
        **d.DEV,
        binary=binary,
        panel=p.PIN,
        protocol=CHECK,
        source=digest(Path(__file__)),
        patch=digest(PATCH),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        models={},
    )
    for m in c.MODELS:
        checkpoint = d.MODELS[m]
        shared = load_checkpoint_file(d.ASSETS / "models" / checkpoint)
        meta = {}
        for li, k in enumerate(c.LANES):
            obs = "obs_lofgo_no_" + d.GAMES[k] + "_plastic_ctm.bin"
            for phase, key in enumerate(ORDERS):
                tag = f"{m}-{k}-{key}"
                log = dest / (tag + ".jsonl")
                with ExitStack() as stack, log.open("x") as f:
                    pairs = {}
                    traces = {}
                    for h in range(0, len(MODES), 2):
                        duo = MODES[h : h + 2]
                        if (phase + li) % 2:
                            duo = duo[::-1]
                        env = []
                        for mode in duo:
                            traces[mode] = dest / (tag + "-" + mode + ".jsonl")
                            env.append(
                                dict(
                                    QUARTZ_WALL_PAIR=mode,
                                    QUARTZ_DEV_LATENCY_LOG=str(traces[mode]),
                                )
                            )
                        session = stack.enter_context(
                            closing(
                                PairedArenaSession(
                                    lane=k,
                                    rc_bin=exe,
                                    ref_bin=exe,
                                    ref_protocol="v13",
                                    rc_env=env[0],
                                    ref_env=env[1],
                                    warmup_requests=0,
                                    ckpt_path=d.ASSETS / "models" / checkpoint,
                                    obs_path=d.ASSETS / "observers" / obs,
                                    shared_model=shared,
                                )
                            )
                        )
                        require(
                            session.ckpt_sha == inv["models"][checkpoint]
                            and session.obs_sha == inv["observers"][obs],
                            "weights",
                        )
                        for s, gs in enumerate((session.rc_gs, session.ref_gs)):
                            gs.worker = Meter(gs.worker)
                            pairs[duo[s]] = session, s
                            for w in range(WARM):
                                req = d.request(k, [], d.A, 99000 + w, True, "virtual")
                                req["virtual_clock_blocks"] = 1
                                require(
                                    "error" not in g.one(session, s, req)["response"],
                                    "warm-up",
                                )
                    for ix in range(256):
                        i = ix if phase == 0 else 255 - ix
                        req = query(k, i, cases[k][i]["moves"])
                        for slot, mode in enumerate(order(ix, phase)):
                            sess, s = pairs[mode]
                            result = g.one(sess, s, req)
                            f.write(
                                d.encode(
                                    dict(
                                        i=i,
                                        mode=mode,
                                        slot=slot,
                                        role=s,
                                        seed=req["seed"],
                                        **result,
                                    )
                                )
                                + "\n"
                            )
                            require(
                                "error" not in result["response"],
                                str(result["response"])[:200],
                            )
                meta[tag] = dict(
                    log=digest(log),
                    traces={mode: digest(z) for mode, z in traces.items()},
                    observer=inv["observers"][obs],
                )
                print(tag, torch.cuda.max_memory_reserved() / 2**20, flush=True)
        report["models"][m] = dict(checkpoint=inv["models"][checkpoint], records=meta)
        del pairs, sess, session, shared, gs
    require(digest(exe) == binary, "binary drift")
    report["peak_mib"] = torch.cuda.max_memory_reserved() / 2**20
    (dest / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
