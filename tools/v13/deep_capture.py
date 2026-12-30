"""Two fixed evaluators on one panel. No action values passed to the search."""

import json
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from .fusion_queries import ask, d
from .fusion_reader import DOC

BASE = d.OUT / "deeper"
OUT = DOC.with_name("quartz-deeper-20261230")
PANEL = BASE / "p1a/checked/panel.jsonl"
EXPECTED = "ae804208657adb78d09699d5be63bf7b746af58606ba678a635360ab87cfdb3f"
LANES = ("othello6", "othello8", "gravity_connect4", "hex5", "gomoku7")


def cases():
    d.require(d.digest(PANEL) == EXPECTED, "panel")
    return [json.loads(s) for s in PANEL.read_text().splitlines()]


def main(model):
    from .l02_architectures import PlanesEncoder
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession
    import torch

    d.require(d.digest(d.BIN) == d.BINARY, "binary")
    inv = d.load_assets()
    path = Path(tempfile.mkdtemp(dir=BASE / ("p1a" if model == "Gen2-174" else "p1b")))
    print(path, flush=True)
    rows = cases()
    name = d.MODELS[model]
    shared = load_checkpoint_file(d.ASSETS / "models" / name)
    manifest = dict(
        **d.DEV,
        panel=EXPECTED,
        binary=d.BINARY,
        source=d.digest(Path(__file__)),
        worker=d.WORKER,
        model=model,
        weight=inv["models"][name],
        device=torch.cuda.get_device_name(),
        lanes={},
    )
    with closing(PlanesEncoder(d.BIN)) as enc, (path / "data.jsonl").open("x") as f:
        for li, lane in enumerate(LANES):
            obs = f"obs_lofgo_no_{d.GAMES[lane]}_plastic_ctm.bin"
            inputs = [r for r in rows if r["lane"] == lane]
            with closing(
                PairedArenaSession(
                    lane=lane,
                    rc_bin=d.BIN,
                    ref_bin=d.BIN,
                    ref_protocol="v13",
                    ckpt_path=d.ASSETS / "models" / name,
                    obs_path=d.ASSETS / "observers" / obs,
                    shared_model=shared,
                    warmup_requests=0,
                )
            ) as sess:
                d.require(
                    sess.ckpt_sha == manifest["weight"]
                    and sess.obs_sha == inv["observers"][obs],
                    "loads",
                )
                gpu = 0
                for i, r in enumerate(inputs):
                    req = dict(moves=r["moves"], legal=r["legal"])
                    root = enc.read(lane, req["moves"])
                    d.require(
                        not root["finished"]
                        and root["player"] == r["player"]
                        and sorted(root["legal"]) == sorted(req["legal"]),
                        "frozen RC root",
                    )
                    seed = 301250000 + li * 1000 + i
                    a = {
                        j: ask(sess, lane, req, seed, j)
                        for j in ((2, 10) if i % 2 == 0 else (10, 2))
                    }
                    gpu += sum(t["gpu_blocks"] > 0 for t in a.values())
                    f.write(
                        d.encode(
                            dict(
                                i=i,
                                lane=lane,
                                seed=seed,
                                root=d.fingerprint([lane, r["moves"]]),
                                short=a[2],
                                long=a[10],
                            )
                        )
                        + chr(10)
                    )
                f.flush()
                manifest["lanes"][lane] = dict(
                    n=len(inputs), gpu=gpu, observer=inv["observers"][obs]
                )
                print(lane, len(inputs), gpu, flush=True)
    manifest["raw"] = d.digest(path / "data.jsonl")
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + chr(10))


if __name__ == "__main__":
    main(sys.argv[1])
