"""Check that the opt-in cannot turn an evaluator-required arena root into a certificate-only response."""

from pathlib import Path
from contextlib import closing
import tempfile
import json
import math
from .deep_capture import d, DOC, OUT, BASE
from .dev_latency import stats


def inspect(z, history, safe):
    # Keep measured visits and proof-only decisions distinct, including a valid off-support choice.
    d.require(z["chosen_idx"] == safe and safe not in history, "wrong defense")
    d.require(
        z.get("policy_source") != "certified_unique_defense"
        and z.get("value_available", True) is True
        and z.get("root_value") is not None
        and math.isfinite(z["root_value"]),
        "no numeric evaluation",
    )
    d.require(
        z["evaluator_loaded"]
        and z["sims_total"] > 0
        and z["gpu_blocks"] > 0
        and z["blocks"] > 0,
        "no measured search",
    )
    p = dict(z["visit_probs"])
    d.require(
        len(p) == len(z["visit_probs"])
        and all(q >= 0 and a not in history for a, q in p.items())
        and math.isclose(sum(p.values()), 1, abs_tol=1e-5),
        "bad visit record",
    )
    return "retained" if p.get(safe, 0) > 0 else "mask_policy_loss"


def main():
    from .worker_v13 import load_checkpoint_file
    from .arena_adapter import PairedArenaSession
    import torch

    lane = "gomoku15_omok"
    binary = BASE / "guard-build/release/mcts_demo"
    d.require(
        d.digest(binary)
        == "32242d4bb8fe2999ea631a67bcd1019d4ccc8d926cf2e6c1f1415963596458c2",
        "wrong binary",
    )
    path = Path(tempfile.mkdtemp(dir=BASE / "guard"))
    print(path, flush=True)
    m = d.MODELS["Gen2-174"]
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
    for k, rows in manifest["rows"].items():
        print(
            k,
            len(rows),
            sum(x["mode"] != "retained" for x in rows),
            sum(x["rtt"] > 8000000 for x in rows),
            stats([x["rtt"] for x in rows]),
        )
    (path / "required.json").write_text(json.dumps(manifest, indent=2) + chr(10))


if __name__ == "__main__":
    main()
