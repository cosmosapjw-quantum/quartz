"""Confirm signed out-of-sample tests for both generations of the new engine."""

import os
from pathlib import Path
import json
from . import a7_study as s, a7_cycle as live
from .dev_replay import require, digest

DST = s.ROOT / "confirm"
FIX = Path(os.getenv("B2", ".")) / "alpha06-sessions/a7_engine01"


def prepare():
    denied = {s.orbit(x) for x in s.read(s.ROOT / "pairs.gz")}
    for name in ("M4", "S4"):
        denied.update(s.orbit(x) for x in s.read(s.ROOT / "paired" / (name + ".gz")))
    s.heldout(
        dest=DST,
        seed="quartz/a7/repeat/untuned/v2",
        forbidden=denied,
        engine=live.binary(),
    )


def main():
    import torch
    from .a7_mix import observe, loadnet

    torch.set_num_threads(1)
    s.a.c.tr.configure()
    refs = {
        "G1": s.a.bases()["G1"][0],
        "C2": s.C2 / "model.pt",
        "C3": s.C3 / "model.pt",
        "C3_no_proof": s.ROOT / "gpu/off/model.pt",
    }
    for n in (1, 2):
        root = FIX / f"round-{n:05}"
        summary = s.read(root / "summary.json")
        file = root / "model.pt"
        require(
            summary["engine"] == live.ENGINE
            and digest(file) == summary["fit"]["candidate"],
            "post-repair identity",
        )
        refs[f"F{n}"] = file
    prior = set(s.read(root / "exposure.gz")[0])
    result = {}
    quiet = s.read(s.ROOT / "paired/quiet.gz")
    for name, folder in (("one", s.ROOT), ("two", DST)):
        proof = s.read(folder / "pairs.gz")
        require(not prior & {s.orbit(x) for x in proof + quiet}, "prior training leak")
        part = {}
        for key, file in refs.items():
            net, _ = loadnet(file)
            part[key] = dict(sha=digest(file), **observe(net, proof, quiet))
            print(name, key, s.sign(part[key]["proof"]["values"]), flush=True)
            del net
        result[name] = part
    (DST / "confirm.json").write_text(json.dumps(result, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
