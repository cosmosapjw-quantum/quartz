"""Re-run required-evaluation and tactical contracts on a pinned timing candidate."""

from pathlib import Path
from contextlib import closing
import json
import os
from .deep_capture import d, DOC, OUT
from .deep_required import inspect
from .deep_defense import exercise
from .deep_tactical import traced
from .dev_tactical import oracle


def required(path, binary, name):
    path.mkdir()
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession
    import torch

    lane = "gomoku15_omok"
    m = d.MODELS[name]
    inv = d.load_assets()
    inputs = [
        (w["history"], w["safe"][0])
        for w in json.loads((DOC / "cert.json").read_text())["cases"]
    ]
    inputs.extend(
        (w["history"], w["action"])
        for w in json.loads((OUT / "train_tactics.json").read_text())["samples"]
    )
    d.require(len(inputs) == 45 and len({tuple(x) for x, y in inputs}) == 45, "panel")
    obs = "obs_lofgo_no_gomoku_plastic_ctm.bin"
    manifest = dict(
        **d.DEV,
        source=d.digest(Path(__file__)),
        device=torch.cuda.get_device_name(),
        binary=d.digest(binary),
        observer=inv["observers"][obs],
        model=inv["models"][m],
        n=45,
        rows={},
    )
    shared = load_checkpoint_file(d.ASSETS / "models" / m)
    raw = path / "moves.jsonl"
    with (
        closing(
            PairedArenaSession(
                lane=lane,
                rc_bin=binary,
                ref_bin=binary,
                ref_protocol="v13",
                rc_env={"QUARTZ_DEV_CERTIFIED_DEFENSE": "1"},
                ref_env={"QUARTZ_DEV_CERTIFIED_DEFENSE": "0"},
                warmup_requests=0,
                ckpt_path=d.ASSETS / "models" / m,
                obs_path=d.ASSETS / "observers" / obs,
                shared_model=shared,
            )
        ) as sess,
        raw.open("x") as f,
    ):
        for i, (h, safe) in enumerate(inputs):
            for clock in ("virtual", "wall"):
                req = d.request(lane, h, d.A, 301278000 + i, True, clock)
                pair = []
                for flag in (0, 1) if i % 2 else (1, 0):
                    srv = sess.rc_srv if flag else sess.ref_srv
                    sess._reset_game(srv)
                    x = srv.send(req, timeout_ms=8000)
                    z = x["response"]
                    f.write(
                        d.encode(
                            dict(
                                response=z,
                                req=req,
                                i=i,
                                flag=flag,
                                ns=x["rtt_ns"],
                                safe=safe,
                            )
                        )
                        + chr(10)
                    )
                    f.flush()
                    mode = inspect(z, h, safe)
                    d.require(
                        z["evaluator_sha256"] == manifest["model"]
                        and z["observer_sha256"] == manifest["observer"]
                        and z["clock"] == clock,
                        "receipt",
                    )
                    pair.append(d.decision(dict(response=z)))
                    manifest["rows"].setdefault(clock + str(flag), []).append(
                        dict(i=i, mode=mode, rtt=x["rtt_ns"], sims=z["sims_total"])
                    )
                if clock == "virtual":
                    d.require(pair[0] == pair[1], "flag altered required evaluation")
    manifest["raw"] = d.digest(raw)
    return manifest


def main():
    out = Path(os.environ["JAN_DEFENSE"])
    out.mkdir()
    binary = Path(os.environ["JB"]) / "charge/target/release/mcts_demo"
    d.require(
        d.digest(binary)
        == "57daf99335dc42e86327f15f43ee6182bbfbc243d22c37dfcdecacabcd654799",
        "build",
    )
    exercise(binary, out / "cases")
    sample = json.loads((out / "cases/results.json").read_text())
    sample.update(source=d.digest(Path(__file__)), oracle=oracle(), gpu={}, clock={})
    for flag in ("0", "1"):
        os.environ["QUARTZ_DEV_CERTIFIED_DEFENSE"] = flag
        folder = out / flag
        folder.mkdir()
        sample["clock"][flag] = traced(binary, folder)
    os.environ.pop("QUARTZ_DEV_CERTIFIED_DEFENSE")
    for model in d.MODELS:
        sample["gpu"][model] = required(out / model, binary, model)
    (out / "summary.json").write_text(json.dumps(sample, indent=2) + chr(10))


if __name__ == "__main__":
    main()
