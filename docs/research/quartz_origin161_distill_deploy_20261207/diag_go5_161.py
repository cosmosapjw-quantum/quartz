#!/usr/bin/env python3
"""C09 diagnostic (go5_cn, V2 vs V at equal CPU per move): replay the first seed's 32 games of the C09 protocol and
record every searched move (side, iterations, CPU, entry CPU, stop reason, clock reads), to locate where V2 loses.
Same openings, budget, ply limit, seeds and binaries as games161.py; output RUN/games161/diag_go5_cn.json."""

import gzip
import json
import sys
import time

import engine161 as E

L = E.L
LANE = "go5_cn"
OUT = E.RUN / "games161"


def main(seed=1595101, tag=""):
    """tag names the output (diag_go5_cn{tag}.json) so that several copies can run at once (concurrency probe)."""
    E.protocol_log("lifetime")
    openings = E.read(E.OUT159 / "data" / LANE / "play.json")[:16]
    with gzip.open(E.RUN160 / "games160" / f"{LANE}.json.gz", "rt") as f:
        old = json.load(f)
    budget, cap = int(old["cpu_budget_ns"]), int(old["ply_limit"])
    frozen = str(E.frozen_model(LANE))
    E.bind_binary(
        E.BINARY161,
        E.read(E.RUN / "native161" / "BUILD161.json")["sha256"],
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    v2 = E.Native(OUT / "logs" / f"diag-{LANE}-v2{tag}.jsonl")
    E.bind_binary(
        E.BINARY160,
        E.BINARY160_SHA,
        kernel="transposed",
        extra_env={"QUARTZ160_V": "1"},
    )
    v160 = E.Native(OUT / "logs" / f"diag-{LANE}-v160{tag}.jsonl")
    games, cpu0 = [], time.process_time_ns()
    try:
        for index, opening in enumerate(openings):
            for side in (1, -1):
                natives = {side: v2, -side: v160}
                history = list(opening["history"])
                state = natives[1].open(LANE, history, features=False)
                natives[1].forget()
                moves = []
                while len(history) < cap and not state["terminal"]:
                    player = state["current_player"]
                    nat = natives[player]
                    nat.open(LANE, history, features=False)
                    r = nat.cpu(
                        frozen,
                        budget,
                        E.seed("game161", LANE, "V2", seed, index, side, len(history)),
                    )
                    moves.append(
                        dict(
                            arm="V2" if player == side else "V160",
                            ply=len(history),
                            iterations=r["iterations"],
                            cpu_ns=r["cpu_used_at_stop_ns"],
                            init_ns=r["initialization_cpu_ns"],
                            reads=r.get("cpu_clock_reads"),
                            stop=r["stop_reason"],
                            move=r["chosen"]["move_id"],
                        )
                    )
                    state = nat.step(r["chosen"]["move_id"], features=False)
                    history = list(state["history"])
                    nat.forget()
                outcome = L.outcome_record(state, side, "ply_limit")
                games.append(
                    dict(
                        opening=index,
                        candidate_player=side,
                        status=outcome["status"],
                        candidate_outcome=outcome["candidate_outcome"],
                        moves=moves,
                    )
                )
    finally:
        lives = dict(V2=v2.close(), V160=v160.close())
    E.write(
        OUT / f"diag_go5_cn{tag}.json",
        dict(
            schema="origin161_go5_diagnostic/v1",
            lane=LANE,
            seed=seed,
            budget_ns=budget,
            ply_limit=cap,
            tag=tag,
            games=games,
            lives=lives,
            loadavg=open("/proc/loadavg").read().split()[:3],
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
            producer_sha256=E.sha(__file__),
        ),
    )
    done = [g for g in games if g["status"] == "completed"]
    print(
        "DIAG_GO5",
        len(games),
        len(done),
        sum((1 + g["candidate_outcome"]) / 2 for g in done) / max(1, len(done)),
    )


if __name__ == "__main__":
    main(
        int(sys.argv[1]) if len(sys.argv) > 1 else 1595101,
        sys.argv[2] if len(sys.argv) > 2 else "",
    )
