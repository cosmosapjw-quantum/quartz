"""C09 streaming transcript audit. Uses the frozen rules engine, never starts MCTS."""

from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import subprocess as sp

from tools.v13.arena_contract import require, require_load, shared_rounds
from tools.v13.opening_contract import digest


@contextmanager
def rules(binary: Path):
    """Return a checker for observed legal histories, including UCI-to-index decoding."""
    with (
        sp.Popen(
            [str(binary), "--coevol166", "planes"],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            text=True,
        ) as planes,
        sp.Popen(
            [str(binary), "--server"],
            stdin=sp.PIPE,
            stdout=sp.PIPE,
            text=True,
            env=dict(os.environ, QUARTZ_V12_RULES_PROBE="1"),
        ) as chess,
    ):

        def send(p, obj):
            p.stdin.write(json.dumps(obj) + "\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline())

        def check(lane, moves, idx, plies, players, outcome):
            if lane == "chess":
                indices = []
                for pos, uci in enumerate(moves):
                    legal = send(
                        chess,
                        dict(
                            cmd="move",
                            game=lane,
                            moves=moves[:pos],
                            diagnostic_legal_only=True,
                        ),
                    )
                    actions = {name: i for i, (_, name) in legal["actions"]}
                    require(uci in actions, "illegal UCI")
                    indices.append(actions[uci])
            else:
                indices = moves
            require(indices[plies:] == idx, "action codec mismatch")
            # Rust planes asserts legality for every action and rejects terminal prefixes.
            last = send(planes, [lane, indices])
            omok_draw = (
                lane == "gomoku15_omok"
                and last["finished"] is False
                and last["player"] == 1
                and last["legal"] == []
                and last["outcome_p1"] == 0
            )
            require(
                (last["finished"] is True or omok_draw)
                and last["outcome_p1"] == outcome,
                "forged terminal",
            )
            if lane.startswith("othello"):
                for step, player in enumerate(players):
                    state = send(planes, [lane, indices[: plies + step]])
                    require(state["player"] == player, "incorrect pass turn")
            else:
                require(
                    all(p == (-1) ** (plies + i) for i, p in enumerate(players)),
                    "incorrect player",
                )

        yield check


def verified_load(folder, claim, freeze, mode, count):
    for name in ("idle.json", "load.json", "stamps.jsonl"):
        require(digest(folder / name) == claim["load_hashes"][name], "load digest")
    idle = json.loads((folder / "idle.json").read_bytes())
    require_load("low", idle, count)
    for tag in ("cpu", "gpu"):
        samples = idle[f"{tag}_samples"]
        require(
            len(samples) > 0
            and all(0 <= v <= 100 for v in samples)
            and abs(sum(samples) / len(samples) - idle[f"mean_{tag}_util_pct"]) < 1e-9,
            "idle samples",
        )
    report = json.loads((folder / "load.json").read_bytes())
    if mode == "shared":
        require(
            sorted(c["core"] for c in report["cpu"])
            == sorted(freeze["shared_load_cpu_cores"])
            and report["gpu"]["k_burst"] == freeze["shared_load_k_burst"],
            "load configuration",
        )
        report["round_stamps"] = [
            json.loads(x) for x in (folder / "stamps.jsonl").read_text().splitlines()
        ]
        report["rounds"] = shared_rounds(report, report["round_stamps"], count)
    else:
        require(report == idle, "inconsistent low-load evidence")
    require_load(mode, report, count)
    require(
        {k: v for k, v in report.items() if k not in ("gpu", "rounds", "round_stamps")}
        == claim["load_check"],
        "load summary",
    )
    return report.get("rounds")


def transcripts(
    folder,
    expected,
    label,
    k,
    binaries,
    model,
    observers,
    windows,
    replay,
    *,
    diagnostic=False,
):
    """Read in exact scheduled order, requiring a bijection of all game and move records."""
    with (
        (folder / "schedule.jsonl").open() as schedule,
        (folder / "games.jsonl").open() as games,
        gzip.open(folder / "moves.jsonl.gz", "rt") as moves,
    ):
        prev = 0
        sequences = {}
        for sched, op in expected:
            require(json.loads(schedule.readline()) == sched, "substituted schedule")
            lane, r = sched["lane"], sched["round"]
            obs = observers[lane]
            for sw in range(2):
                g = json.loads(games.readline())
                gid = f"g01_k{k}/{label}/{r}/{lane}/{r}/{sw}"
                opening = op["moves"]
                post = g["moves"][len(opening) :]
                rc = 1 if sched["first_rc_p1"] != bool(sw) else -1
                winner = g["outcome_p1"]
                require(
                    g["game_id"] == gid
                    and (g["round"], g["lane"], g["pair"], g["swap"])
                    == (r, lane, r, sw)
                    and g["opening_hash"] == op["opening_hash"]
                    and g["open_plies"] == len(opening)
                    and g["moves"][: len(opening)] == opening
                    and post,
                    "game mismatch",
                )
                require(
                    g["rc_player"] == rc
                    and g["rc_is_p1"] is (rc == 1)
                    and g["terminal"] is True
                    and g["cap_hit"] is False
                    and winner in (-1, 0, 1)
                    and g["score"] == (1 + rc * winner) / 2,
                    "invalid score/terminal",
                )
                require(
                    g["evaluator_sha256"] == model
                    and g["observer_sha256"] == obs
                    and (g["rc_bin_sha256"], g["ref_bin_sha256"])
                    == (binaries["rc"], binaries["ref"]),
                    "game identity",
                )
                player = op["next_player"]
                counts = {"rc": 0, "ref": 0}
                idx, players, rows = [], [], []
                for step, action in enumerate(post):
                    row = json.loads(moves.readline())
                    side = "rc" if player == rc else "ref"
                    counts[side] += 1
                    seq = row["seq"]
                    require(
                        type(seq) is int and seq > sequences.get((lane, side), 0),
                        "reused sequence",
                    )
                    sequences[lane, side] = seq
                    require(
                        row["k"] == f"{gid}/{step}/{side}/{seq}"
                        and (row["s"], row["r"], row["sw"], row["l"])
                        == (side, r, sw, lane),
                        "request key",
                    )
                    require(
                        (row["ev"], row["obs"], row["binary"])
                        == (model, obs, binaries[side]),
                        "wrong model",
                    )
                    t, end = row["t_send_mono_ns"], row["t_recv_mono_ns"]
                    require(
                        type(t) is type(end) is int
                        and prev <= t < end
                        and end - t == row["rtt_ns"],
                        "RTT",
                    )
                    if windows is not None:
                        require(
                            windows[r]["begin_ns"] <= t < end <= windows[r]["end_ns"],
                            "outside load window",
                        )
                    prev = end
                    q, a = (
                        json.loads(row["request_wire"]),
                        json.loads(row["response_wire"]),
                    )
                    fixed = diagnostic and side == "ref"
                    require(
                        q
                        == dict(
                            cmd="move",
                            game=lane,
                            moves=g["moves"][: len(opening) + step],
                            controller_mode="fixed" if fixed else "quartz_prod",
                            budget_scope="request",
                            budget_us=8000,
                            hard_budget=True,
                            require_evaluator=True,
                            seed=sched["seed"] + step,
                            include_visit_probs=False,
                            budget_reserve_us=1250,
                        ),
                        "request",
                    )
                    require(
                        a["controller_mode"]
                        == ("fixed_v5eb" if fixed else "quartz_prod"),
                        "unexpected controller",
                    )
                    require(
                        "error" not in a
                        and a["clock"] == "wall"
                        and a["evaluator_loaded"] is True
                        and (a["budget_scope"], a["budget_us"], a["budget_reserve_us"])
                        == ("request", 8000, 1250)
                        and (a["evaluator_sha256"], a["observer_sha256"])
                        == (model, obs),
                        "response",
                    )
                    require(
                        action
                        == (a["move_str"] if lane == "chess" else a["chosen_idx"]),
                        "action",
                    )
                    final = step + 1 == len(post)
                    if final:
                        omok_reply_draw = (
                            lane == "gomoku15_omok"
                            and a["next_is_terminal"] is False
                            and type(a.get("next_legal_count")) is int
                            and a["next_legal_count"] == 0
                            and a.get("next_player") == 1
                            and a["next_outcome_p1"] == 0
                            and winner == 0
                        )
                        require(
                            (
                                a["next_is_terminal"] is True
                                and a["next_outcome_p1"] == winner
                            )
                            or omok_reply_draw,
                            "terminal reply",
                        )
                    else:
                        require(
                            a["next_is_terminal"] is False
                            and a["next_outcome_p1"] == 0
                            and a.get("next_legal_count") != 0,
                            "terminal reply",
                        )
                    idx.append(a["chosen_idx"])
                    players.append(player)
                    player = a["next_player"]
                    rows.append(row)
                require(
                    (g["rc_moves"], g["ref_moves"]) == (counts["rc"], counts["ref"]),
                    "omitted request",
                )
                replay(lane, g["moves"], idx, len(opening), players, winner)
                yield g, rows
        require(
            not (games.readline() or moves.readline() or schedule.readline()),
            "extra transcript rows",
        )
