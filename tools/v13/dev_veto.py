"""Replay flagged Omok decisions through the pinned terminal/legality encoder."""

from __future__ import annotations
from contextlib import closing
import gzip
import sys
import json
from . import dev_replay as d


def loss_witness(read, history, player, action):
    child = read(history + [action])
    if child["finished"]:
        return dict(terminal=child["outcome_p1"], replies=[], checked=0)
    d.require(child["player"] == -player, "unexpected side to move")
    wins = []
    for reply in child["legal"]:
        leaf = read(history + [action, reply])
        if leaf["finished"] and leaf["outcome_p1"] == -player:
            wins.append(reply)
    return dict(terminal=None, replies=wins, checked=len(child["legal"]))


def run(folder):
    from .l02_architectures import PlanesEncoder

    lane = "gomoku15_omok"
    path = folder / (lane + ".jsonl.gz")
    panel = json.loads((folder / "panel.json").read_text())
    d.require(
        d.digest(d.BIN) == panel["binary"] == d.BINARY
        and d.digest(path) == panel["files"][path.name],
        "unverified panel",
    )
    cases = []
    with closing(PlanesEncoder(d.BIN)) as enc, gzip.open(path, "rt") as f:

        def read(h):
            return enc.read(lane, h)

        for pair in map(json.loads, f):
            for g in pair["games"]:
                for r in g["rows"]:
                    visits = dict(r["visit_probs"])
                    a = r["chosen_idx"]
                    if a in visits:
                        continue
                    hist = g["moves"][: r["ply"]]
                    root = read(hist)
                    d.require(
                        root["player"] == r["player"]
                        and a in root["legal"]
                        and set(visits) <= set(root["legal"]),
                        "wrong prefix",
                    )
                    chosen = loss_witness(read, hist, root["player"], a)
                    supported = {
                        i: loss_witness(read, hist, root["player"], i) for i in visits
                    }
                    cases.append(
                        dict(
                            role=pair["role"],
                            gid=pair["gid"],
                            arm=g["arm"],
                            ply=r["ply"],
                            chosen=a,
                            selected_result=chosen,
                            visited_results=supported,
                            all_supported_lose=all(
                                z["replies"] for z in supported.values()
                            ),
                            chosen_avoids_loss=(
                                not chosen["replies"]
                                and chosen["terminal"] != -root["player"]
                            ),
                        )
                    )
    return dict(
        **d.DEV,
        binary=d.BINARY,
        input=d.digest(path),
        flagged=len(cases),
        support_all_loses=sum(c["all_supported_lose"] for c in cases),
        avoids=sum(c["chosen_avoids_loss"] for c in cases),
        cases=cases,
    )


if __name__ == "__main__":
    out = d.OUT / "p01/veto"
    out.mkdir(parents=True, exist_ok=True)
    record = run(d.Path(sys.argv[1]))
    with (out / "veto.json").open("x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print({k: v for k, v in record.items() if k != "cases"})
