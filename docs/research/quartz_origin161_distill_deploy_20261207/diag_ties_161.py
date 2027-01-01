#!/usr/bin/env python3
"""C09 follow-up: how often the temperature-0 decision meets a tie at the maximum root visit count, per lane.

The base engine chooses max_by_key(visits) over the root edges; Rust's max_by_key returns the last maximal element,
so among tied edges the decision depends on the stored edge order. For each lane this probe runs the V2 engine at
fixed N in {32, 128} on up to 32 opening positions (frozen L-w32 network), and package V with a 1 ns CPU budget
(zero simulations), and records: whether the maximum visit count is tied, the prior rank of the chosen edge among
the tied edges, and whether the zero-simulation answer is the prior's least likely legal move.
Output RUN/games161/diag_ties.json."""

import json
import sys
import time

import engine161 as E

OUT = E.RUN / "games161"


def prior_of(response):
    ev = response.get("root_evaluation") or {}
    return {p["move_id"]: p["prob"] for p in ev.get("policy", [])}


def main(limit=32):
    E.protocol_log("lifetime")
    rows, cpu0 = {}, time.process_time_ns()
    E.bind_binary(
        E.BINARY161,
        E.read(E.RUN / "native161" / "BUILD161.json")["sha256"],
        kernel="transposed",
        extra_env={"QUARTZ161_V2": "1"},
    )
    v2 = E.Native(OUT / "logs" / "ties-v2.jsonl")
    E.bind_binary(
        E.BINARY160,
        E.BINARY160_SHA,
        kernel="transposed",
        extra_env={"QUARTZ160_V": "1"},
    )
    v160 = E.Native(OUT / "logs" / "ties-v160.jsonl")
    try:
        for lane in E.lanes():
            frozen = str(E.frozen_model(lane))
            seen, positions = set(), []
            for opening in E.read(E.OUT159 / "data" / lane / "play.json"):
                h = tuple(opening["history"])
                if h not in seen:
                    seen.add(h)
                    positions.append(list(h))
                if len(positions) == limit:
                    break
            lane_rows = []
            for k, history in enumerate(positions):
                state = v2.open(lane, history, features=False)
                if state["terminal"]:
                    v2.forget()
                    continue
                row = dict(index=k)
                for n in (32, 128):
                    r = v2.fixed(frozen, n, E.seed("ties161", lane, k, n), scores=True)
                    prior = prior_of(r)
                    visits = {p["move_id"]: p["visits"] for p in r["policy"]}
                    top = max(visits.values())
                    tied = [m for m, v in visits.items() if v == top]
                    order = sorted(tied, key=lambda m: -prior.get(m, 0.0))
                    row[f"N{n}"] = dict(
                        tied=len(tied),
                        chosen=r["chosen"]["move_id"],
                        chosen_rank_in_tie=order.index(r["chosen"]["move_id"])
                        if r["chosen"]["move_id"] in order
                        else None,
                        tied_priors=[prior.get(m, 0.0) for m in order],
                        top_visits=top,
                        legal=len(visits),
                        prior_sharpness=max(prior.values()) if prior else None,
                    )
                v2.forget()
                v160.open(lane, history, features=False)
                r0 = v160.cpu(frozen, 1, E.seed("ties161", lane, k, 0), scores=True)
                prior = prior_of(r0)
                row["zero"] = dict(
                    iterations=r0["iterations"],
                    chosen=r0["chosen"]["move_id"],
                    is_argmin=bool(prior)
                    and r0["chosen"]["move_id"] == min(prior, key=prior.get),
                    is_argmax=bool(prior)
                    and r0["chosen"]["move_id"] == max(prior, key=prior.get),
                )
                v160.forget()
                lane_rows.append(row)
            rows[lane] = lane_rows
            print(
                "TIES",
                lane,
                len(lane_rows),
                sum(r["N32"]["tied"] > 1 for r in lane_rows),
                sum(r["N128"]["tied"] > 1 for r in lane_rows),
                sum(r["zero"]["is_argmin"] for r in lane_rows),
                flush=True,
            )
    finally:
        lives = dict(V2=v2.close(), V160=v160.close())
    E.write(
        OUT / "diag_ties.json",
        dict(
            schema="origin161_ties_diagnostic/v1",
            rows=rows,
            lives=lives,
            allin_cpu_ns=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lives.values()),
            producer_sha256=E.sha(__file__),
        ),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 32)
