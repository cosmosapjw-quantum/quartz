"""Post-hoc, leave-generating-seed-out assay on off-support roots in fresh games."""

from collections import Counter
from contextlib import closing
import gzip
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import tempfile
from . import deep_train as t
from . import dev_cert as cert
from .dev_replay import (
    BIN,
    BINARY,
    OUT,
    DEV,
    GAMES,
    encode,
    digest,
    require,
    fingerprint,
)

NATIVE = OUT / "fusion/cert/tmpzi75k8uj/cert_omok"
NATIVE_SHA = "0f246259a353a459cc70629b4f631fc813808e068d8c2df70245239c913b23b1"


def extract(panel, folders):
    samples = []
    for archive, folder in zip(panel["archives"], folders, strict=True):
        require(archive["sha"] == digest(folder / "play.json"), "unbound arena")
        report = json.loads((folder / "play.json").read_text())
        seed = archive["seed"]
        for lane in GAMES:
            for treatment in ("mask", "proof"):
                history = []
                name = f"{treatment}-{lane}.jsonl.gz"
                require(digest(folder / name) == report["raw"][name], "move digest")
                with gzip.open(folder / name, "rt") as stream:
                    for row in map(json.loads, stream):
                        op = panel["training"]["ops"][lane][t.SEEDS.index(seed)]
                        if row["ply"] == op["open_plies"]:
                            history = op["indices"].copy()
                        require(len(history) == row["ply"], "prefix")
                        z = row["response"]
                        a = z["chosen_idx"]
                        if a not in dict(z["visit_probs"]):
                            require(lane == cert.LANE, "unsupported rule")
                            samples.append(
                                dict(
                                    seed=seed,
                                    treatment=treatment,
                                    seat=row["q_seat"],
                                    arm=row["model_source"],
                                    history=history.copy(),
                                    player=row["player"],
                                    action=a,
                                    visits=z["visit_probs"],
                                )
                            )
                        history.append(a)
    expected = sum(
        y["off_support"] for g in panel["games"] for y in g["counts"].values()
    )
    require(len(samples) == expected and samples, "off-support mismatch")
    return samples


def verify(samples, states, folder):
    require(digest(NATIVE) == NATIVE_SHA and digest(BIN) == BINARY, "changed rules")
    lines = ["O " + " ".join(map(str, s["history"])) for s in samples]
    native = subprocess.check_output(
        [str(NATIVE)], input="\n".join(lines) + "\n", text=True
    )
    (folder / "native.txt").write_text(native)
    with (folder / "proofs.jsonl").open("x") as log:
        for sample, line in zip(samples, native.splitlines(), strict=True):
            n, m, bad, _, full = line.split(maxsplit=4)
            root = states(sample["history"])
            witness = cert.exhaustive(
                states, sample["history"], sample["player"], root["legal"]
            )
            require(
                witness["safe"] == json.loads(full)
                and int(n) == len(root["legal"])
                and int(m) == witness["checked"]
                and int(bad) == sum(map(len, witness["replies"].values())),
                "rule mismatch",
            )
            kind, _ = cert.project(root["legal"], witness["safe"], sample["visits"])
            sample.update(
                legal=int(n),
                pairs=int(m),
                bad=int(bad),
                safe=witness["safe"],
                kind=kind,
                witness=fingerprint(witness),
            )
            log.write(encode(witness) + "\n")


def eligible(sample, origins, seed):
    return seed not in origins[sample["key"]] and sample["safe"] == [sample["action"]]


def main(train, summary, folders):
    import torch
    from . import dev_learning as learn
    from . import dev_return as arena

    folder = Path(tempfile.mkdtemp(dir=t.DEST, prefix="tactics-"))
    print(folder, flush=True)
    panel = json.loads(summary.read_text())
    require(digest(train / "training.json") == panel["train_sha"], "foreign fit")
    samples = extract(panel, folders)
    origins = {}
    with closing(learn.PlanesEncoder(BIN)) as enc:

        def states(h):
            return enc.read(cert.LANE, h)

        verify(samples, states, folder)
        inputs = []
        for s in samples:
            x = states(s["history"])
            s["key"] = learn.symmetry_orbit_key_v174(cert.LANE, x)[2]
            origins.setdefault(s["key"], set()).add(s["seed"])
            inputs.append({**x, "lane": cert.LANE})
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # No target/return in the network batch. The oracle is applied only to logits.
    b = learn.build_batch(inputs)
    require("pi" not in b and "z" not in b, "leaked labels")
    scores = []
    for fit in panel["training"]["fits"]:
        seed, mode = fit["seed"], fit["treatment"]
        net = arena.load_network(train / f"{mode}-{seed}.pt", seed, fit["ckpt_sha256"])
        with torch.inference_mode():
            logits = net.reader(b)[0]
            lp = logits.log_softmax(1)
            seen = set()
            for i, s in enumerate(samples):
                if s["key"] in seen or not eligible(s, origins, seed):
                    continue
                seen.add(s["key"])
                j = inputs[i]["legal"].index(s["action"])
                rank = 1 + int(((lp[i] > lp[i, j]) & b["M"][i]).sum())
                scores.append(
                    dict(
                        key=s["key"],
                        model_seed=seed,
                        mode=mode,
                        rank=rank,
                        ce=-float(lp[i, j]),
                        top1=int(lp[i].argmax()) == j,
                    )
                )
        del net
    totals = {}
    for m in t.MODES:
        rows = [r for r in scores if r["mode"] == m]
        require(rows, "no eligible roots")
        totals[m] = dict(
            n=len(rows),
            ce=mean(x["ce"] for x in rows),
            rank=mean(x["rank"] for x in rows),
            hits=sum(x["top1"] for x in rows),
        )
    counts = dict(
        roots=len(samples),
        orbits=len(origins),
        legal=sum(s["legal"] for s in samples),
        pairs=sum(s["pairs"] for s in samples),
        winning=sum(s["bad"] for s in samples),
        kind=Counter(s["kind"] for s in samples),
        unique=sum(s["safe"] == [s["action"]] for s in samples),
    )
    output = dict(
        **DEV,
        post_hoc=True,
        train_summary=digest(summary),
        source=digest(Path(__file__)),
        checker=digest(Path(cert.__file__)),
        binary=BINARY,
        native=NATIVE_SHA,
        raw=digest(folder / "proofs.jsonl"),
        counts=counts,
        totals=totals,
        samples=samples,
        scores=scores,
    )
    (folder / "tactics.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(counts, totals)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), list(map(Path, sys.argv[3:])))
