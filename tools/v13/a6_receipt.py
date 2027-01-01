"""Cold inspection of the two-store training journal. No GPU required."""

import gzip
import json
from pathlib import Path
import os
from collections import Counter
from quartz import evaluate_panel
from . import a6_state as journal, a6_play as a, a6_proof as p, a6_report as rep
from .dev_replay import fingerprint, digest, require


def inspect(name, depth):
    import torch
    import re

    require(
        re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,48}", name) and depth > 0, "campaign"
    )
    primary = p.ROOT / "sessions" / name
    backup = Path(os.environ["Z"]) / "alpha06/live" / name
    root = Path(os.environ["B2"]) / "alpha06-sessions" / name
    for d in [primary, backup, root]:
        require(d.is_dir(), "missing store")
    head = journal.load(primary, backup)
    require(
        head and not head["degraded"] and head["generation"] == depth, "journal head"
    )
    previous = a.bases()["G1"][1]
    prior = 0
    results = []
    for k in range(1, depth + 1):
        path = root / f"round-{k:05}"
        summary = a.c.tr.read(path / "summary.json")
        roster = a.c.tr.read(path / "roster.json")
        ledger = a.c.tr.read(path / "ledger.json")
        trial = evaluate_panel(campaign=True, **ledger)["attempts"][-1]
        require(trial == summary["panel"] and len(ledger["attempts"]) == k, "ledger")
        for store in (primary, backup):
            require(
                a.c.tr.read(store / f"registration-{k:05}.json")
                == dict(registration=trial["registration"]),
                "witness",
            )
        fit = summary["fit"]
        require(
            digest(path / "model.pt") == trial["candidate"] == fit["candidate"]
            and fit["parent"] == previous,
            "model lineage",
        )
        previous = trial["candidate"]
        state = torch.load(path / "resume.pt", weights_only=True, map_location="cpu")
        order = state["order"].tolist()
        require(
            fingerprint(order) == fit["order"]
            and sorted(order) == list(range(fit["natural"] + fit["proof"]))
            and state["model"] == previous,
            "batch",
        )
        steps = {int(x["step"]) for x in state["optimizer"]["state"].values()}
        prior += len(fit["losses"])
        require(steps == {prior}, "optimizer continuity")
        games = json.loads(gzip.decompress((path / "games.gz").read_bytes()))
        require(
            fingerprint(games) == summary["games"]
            and len(games) == summary["training"] + summary["evaluation"],
            "archives",
        )
        raw = []
        records = []
        seen = Counter()
        outcomes = Counter()
        for i, g in enumerate(games):
            role = "train" if i < summary["training"] else "eval"
            records.append(rep.replay(g, roster[role][g["index"]], role))
            seen[g["termination"]] += 1
            if role == "train":
                if g["actors"][1] == "sf":
                    outcomes[str(g["seat"] * g["winner"])] += 1
            else:
                w = ledger["anchors"]
                raw.append(
                    rep.row(
                        g,
                        ledger["protocol"],
                        dict(
                            random=a.RAND,
                            child=previous,
                            G0=w["initial"],
                            G1=w["incumbent"],
                            parent=fit["parent"],
                        ),
                    )
                )
        require(raw == ledger["attempts"][-1]["rows"], "PGN rating mismatch")
        results.append(
            dict(
                summary=summary,
                plies=sum(len(g["moves"]) for g in games),
                terminations=seen,
                stockfish=outcomes,
                optimizer_steps=prior,
                slots=len(state["optimizer"]["state"]),
                resume=digest(path / "resume.pt"),
            )
        )
    require(
        head["metadata"]["attempts"] == ledger["attempts"]
        and digest(head["files"]["model.pt"]) == previous
        and digest(head["files"]["resume.pt"]) == results[-1]["resume"],
        "disconnected head",
    )
    return dict(
        results=results,
        receipt=head["receipt"],
        opponent_allowed=head["opponent_allowed"],
        ledger=ledger,
    )


if __name__ == "__main__":
    import sys

    print(json.dumps(inspect(sys.argv[1], int(sys.argv[2])), indent=1, allow_nan=False))
