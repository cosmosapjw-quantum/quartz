"""Fresh paired endpoints recorded with the same reference binary for both horizons."""

from pathlib import Path
import sys
import json
from . import paid_leaf as p
from .dev_replay import digest, require

PANEL = p.ROOT / "fresh/new/panel.jsonl"
PIN = "8a182399c2aa607a0df1eb138322b8f317035dd575e81f07dedf74a6438f6620"
PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "docs/research/quartz-paid-20270101/PREDICT.md"
)


def measure(sess, lane, r, blocks):
    srv, gs = sess.ref_srv, sess.ref_gs
    sess._reset_game(srv)
    req = p.d.request(lane, r["moves"], p.d.A, r["seed"], True, "virtual")
    req["virtual_clock_blocks"] = blocks
    got = p.t.measure(srv, gs, req)
    z = got["response"]
    require(
        z["observer_sha256"] == sess.obs_sha
        and z["evaluator_sha256"] == sess.ckpt_sha
        and z["clock"] == "virtual"
        and z["controller_mode"] == p.d.A
        and z["chosen_idx"] in r["legal"],
        "identity",
    )
    require(z["gpu_blocks"] == len(got["work"]["requests"]) == 1, "neural cost")
    return dict(
        actual={k: z[k] for k in p.t.FIELDS},
        work=got["work"],
        rtt=got["rtt_ns"],
        **gs.worker.extra,
    )


def record(sess, pool, listener, lane, size, model, log, smoke):
    n = 0
    for r in p.inputs(size, lane):
        i = r["i"]
        r["seed"] = 5401000 + p.LANES.index(lane) * 1000 + i
        z = {k: measure(sess, lane, r, k) for k in ((3, 10) if i % 2 else (10, 3))}
        a, b = z[3], z[10]
        require(a["work"] == b["work"] and a["keys"] == b["keys"], "gpu drift")
        require(
            (a["actual"]["sims_total"], b["actual"]["sims_total"])
            in ((16, 16), (48, 160)),
            "block drift",
        )
        if a["actual"]["sims_total"] == 16:
            require(a["actual"] == b["actual"], "automatic")
        else:
            n += 1
        p.t.log(log, dict(i=i, seed=r["seed"], short=a, long=b))
    require(i == 255, "panel")
    return dict(
        arrivals=i + 1,
        eligible=n,
        used_binary=p.BASE,
        source=digest(Path(__file__)),
        protocol=digest(PROTOCOL),
    )


def main(dest):
    require(digest(PANEL) == PIN, "panel")
    old = p.PANEL[8]
    try:
        p.PANEL[8] = PANEL
        p.run(dest, 8, p.MODELS, record)
    finally:
        p.PANEL[8] = old
    path = dest / "manifest.json"
    obj = json.loads(path.read_text())
    obj["unused_probe"] = obj.pop("binary")
    obj["binary"] = p.BASE
    (dest.parent / "endpoints.json").write_text(json.dumps(obj, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
