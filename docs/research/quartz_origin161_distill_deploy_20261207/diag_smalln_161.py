#!/usr/bin/env python3
"""C09 diagnostic: the move each engine returns at very small search sizes, on go5_cn positions.

Package V (Origin160) answers a search whose budget is gone at entry with zero simulations; the V2 bundle runs one
simulation first (root minimum). This probe records, per position, the 0-simulation answer of package V (CPU budget
of 1 ns), the fixed-N answers of V2 for N in {1, 2, 4, 8, 32, 128}, and the network's prior argmax, with the root
edge scores when the native reports them. Output RUN/games161/diag_smalln_go5_cn.json."""

import gzip
import json
import time

import engine161 as E

LANE = "go5_cn"
OUT = E.RUN / "games161"


def positions(limit=64):
    """Distinct positions met by V2 in the quiet replay (side to move, history), in game order."""
    seen, out = set(), []
    with gzip.open(E.RUN160 / "games160" / f"{LANE}.json.gz", "rt") as f:
        json.load(f)  # budget source only; positions come from the opening book below
    for opening in E.read(E.OUT159 / "data" / LANE / "play.json")[:32]:
        h = tuple(opening["history"])
        if h not in seen:
            seen.add(h)
            out.append(list(h))
    return out[:limit]


def main():
    E.protocol_log("lifetime")
    frozen = str(E.frozen_model(LANE))
    E.bind_binary(
        E.BINARY161,
        E.read(E.RUN / "native161" / "BUILD161.json")["sha256"],
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    v2 = E.Native(OUT / "logs" / "smalln-v2.jsonl")
    E.bind_binary(
        E.BINARY160,
        E.BINARY160_SHA,
        kernel="transposed",
        extra_env={"QUARTZ160_V": "1"},
    )
    v160 = E.Native(OUT / "logs" / "smalln-v160.jsonl")
    rows, cpu0 = [], time.process_time_ns()
    try:
        for k, history in enumerate(positions()):
            row = dict(index=k, plies=len(history))
            v160.open(LANE, history, features=False)
            r0 = v160.cpu(frozen, 1, E.seed("smalln161", k, 0), scores=True)
            row["v160_zero"] = dict(
                move=r0["chosen"]["move_id"],
                iterations=r0["iterations"],
                stop=r0["stop_reason"],
                scores=r0.get("root_action_scores"),
                source=r0.get("root_action_scores_source"),
                evaluation=r0.get("root_evaluation"),
                policy=r0.get("policy"),
                visits=r0.get("root_visits"),
            )
            v160.forget()
            v2.open(LANE, history, features=False)
            for n in (1, 2, 4, 8, 32, 128):
                r = v2.fixed(frozen, n, E.seed("smalln161", k, n), scores=True)
                row[f"v2_N{n}"] = dict(
                    move=r["chosen"]["move_id"],
                    iterations=r["iterations"],
                    scores=r.get("root_action_scores"),
                    source=r.get("root_action_scores_source"),
                    policy=r.get("policy"),
                    visits=r.get("root_visits"),
                )
            v2.forget()
            rows.append(row)
    finally:
        lives = dict(V2=v2.close(), V160=v160.close())
    E.write(
        OUT / "diag_smalln_go5_cn.json",
        dict(
            schema="origin161_smalln_diagnostic/v1",
            lane=LANE,
            rows=rows,
            lives=lives,
            keys_example=sorted(r0.keys()),
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
            producer_sha256=E.sha(__file__),
        ),
    )
    same = {
        n: sum(r[f"v2_N{n}"]["move"] == r["v160_zero"]["move"] for r in rows)
        for n in (1, 2, 4, 8, 32, 128)
    }
    print(
        "SMALLN",
        len(rows),
        json.dumps(same),
        "pass_at_N1",
        sum(r["v2_N1"]["move"] == 25 for r in rows),
    )


if __name__ == "__main__":
    main()
