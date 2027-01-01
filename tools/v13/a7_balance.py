"""One prospective repair: empirical risk by task rather than by sample."""

from contextlib import closing
from unittest.mock import patch
from pathlib import Path
import json
import torch
from .a7_mix import (
    l,
    q,
    d,
    f,
    a,
    C2,
    C3,
    ROOT,
    D,
    read,
    digest,
    observe,
    loadnet,
    require,
    fingerprint,
)
from .a7_study import heldout, orbit
from .a7_confirm import DST, FIX
from .a7_cycle import binary

OUT = ROOT / "balance"


def prepare():
    forbidden = {orbit(x) for folder in (ROOT, DST) for x in read(folder / "pairs.gz")}
    forbidden.update(
        h for group in read(FIX / "round-00002/exposure.gz") for h in group
    )
    heldout(
        dest=OUT,
        seed="quartz/a7/unseen/task_mean/v1",
        forbidden=forbidden,
        engine=binary(),
    )


def main():
    torch.set_num_threads(1)
    a.c.tr.configure()
    games = read(C3 / "games.gz")
    ops = read(C3 / "roster.json")["train"]
    natural = []
    with closing(l.PlanesEncoder(q.wire())) as enc:
        for g in games[:32]:
            natural.extend(f.rows_for(g, ops[g["index"]], enc, l))
    proof = read(d.DST / "data.gz")["train"]
    state = torch.load(C3 / "resume.pt", map_location="cpu", weights_only=True)
    ids = iter(state["order"].split(l.BATCH_SZ))

    def balanced(net, b, order, optimizer):
        net.train()
        source = next(ids).to(device="cuda") < len(natural)
        # Only the two population sizes set the relative weight. Gradient clipping
        # is identical to the C3 trial, including on the last partial batch.
        weight = (
            torch.where(source, 1 / len(natural), 1 / len(proof))
            * (len(natural) + len(proof))
            / 2
        )
        logits, v, *_ = net(b)
        ce, mse = f.loss_terms(logits, b, v)
        loss = (weight * (b["policy"] * ce + mse)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        return [loss.item()]

    with patch.object(d, "train", balanced):
        fit = q.optimize(OUT, natural, proof, C2 / "model.pt", C2 / "resume.pt", 3, l)
    require(fit["order"] == fingerprint(state["order"].tolist()), "order")
    models = {
        "balanced": OUT,
        "C3": C3,
        "C3_no_proof": ROOT / "gpu/off",
        "C2": C2,
        "F1": FIX / "round-00001",
        "F2": FIX / "round-00002",
    }
    results = {}
    for label, folder in models.items():
        net, _ = loadnet(folder / "model.pt")
        results[label] = observe(net, read(OUT / "pairs.gz"), read(D / "quiet.gz"))
        print(
            label,
            results[label]["proof"]["mse"],
            results[label]["control"]["mse"],
            flush=True,
        )
        del net
    out = dict(
        fit=fit,
        results=results,
        source=digest(Path(__file__)),
        witness=digest(OUT / "witness.json"),
    )
    (OUT / "balance.json").write_text(json.dumps(out, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
