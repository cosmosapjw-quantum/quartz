"""Deterministic actual-server GQ4 and original-rule checks across five games."""

import json
import os
import subprocess
import random
import hashlib
from pathlib import Path
from collections import Counter
from prototype.gq4.adapter import Gate, GAMES
from contextlib import contextmanager


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


seed = 1502701


@contextmanager
def server(bin, env):
    with subprocess.Popen(
        [str(bin), "--server"],
        env=env,
        text=True,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as p:

        def ask(req):
            print(json.dumps(req, allow_nan=False), file=p.stdin, flush=True)
            return json.loads(p.stdout.readline())

        try:
            yield ask
        finally:
            p.stdin.close()
            assert p.wait(timeout=4) == 0


def main():
    if not __debug__:
        raise RuntimeError("must enable validation")
    rng = random.Random(seed)
    old = next((Path(os.environ["L"]) / "install").glob("*/bin/proto_gate"))
    exe = Path(os.environ["D_BUILD"]) / "native/release/mcts_demo"
    env = dict(
        os.environ,
        QUARTZ_V12_RULES_PROBE="1",
        RAYON_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )

    q = dict(
        cmd="move",
        game="gomoku7",
        moves=[],
        controller_mode="quartz_prod",
        require_evaluator=False,
        include_visit_probs=True,
        virtual_clock_blocks=1,
        virtual_clock_step_ns=500000,
        budget_us=8000,
        seed=555,
        gq4="veto",
        gq4_trace=True,
    )
    out = dict(
        scope="development_only",
        eligible_for_confirmation=False,
        eligible_for_release=False,
        seed=seed,
        source={
            x.name: digest(x)
            for x in sorted(
                (Path(__file__).resolve().parents[2] / "src/alpha2").iterdir()
            )
            if x.is_file()
        },
        reference_adapter=digest(
            Path(__file__).resolve().parents[2] / "prototype/gq4/adapter.py"
        ),
        engine=digest(exe),
        oracle=digest(Path(os.environ["BIN"])),
        reference_proof=digest(old),
        benchmark=digest(Path(__file__)),
        invalid=[],
        games={},
    )
    with (
        server(exe, env) as ask,
        server(os.environ["BIN"], env) as oracle,
        Gate(old) as alpha,
    ):
        for edit in [
            dict(gq4=1),
            dict(gq4="false"),
            dict(gq4_trace=1),
            dict(game="gomoku15_omok"),
            dict(game="tictactoe"),
            dict(controller_mode="baseline"),
            dict(controller_mode="fixed"),
            dict(cmd="search"),
            dict(board=[0] * 49, player=1),
            dict(player=1),
            dict(moves=[0, 0]),
            dict(moves=[0, 7, 1, 8, 2, 16, 3]),
            dict(moves=[0, 7, 1, 8, 2, 16], require_evaluator=True),
            dict(diagnostic_legal_only=True),
            dict(moves=[True]),
            dict(moves=[-1]),
            dict(moves=[64]),
            dict(ply=1),
            dict(cmd="gq4_replay", chosen_idx=4, visit_probs=[[4, 0.5], [4, 0.5]]),
            dict(cmd="gq4_replay", chosen_idx=4, visit_probs=[[4, 0.8]]),
        ]:
            r = ask(dict(q, **edit))
            assert "error" in r and "chosen_idx" not in r, (edit, r)
            out["invalid"].append(r["error_code"])
        for game, cap in GAMES.items():
            stats = Counter()
            for j in range(14):
                moves = []
                for h in range(121):
                    response = ask(
                        dict(q, game=game, moves=moves, seed=seed + 1000 * j + h)
                    )
                    assert "chosen_idx" in response, (game, moves, response)
                    meta = response["gq4"]

                    def cb():
                        assert not meta["skipped"]
                        return meta["first"], response["visit_probs"]

                    a1 = alpha.choose(game, moves, cb)
                    z = meta["proof"]["bounds"]
                    assert (
                        a1.action,
                        a1.first,
                        a1.skipped,
                        a1.proof["bounds"],
                        a1.probes,
                    ) == (
                        response["chosen_idx"],
                        meta["first"],
                        meta["skipped"],
                        z,
                        meta["probes"],
                    )
                    assert response["move"] == a1.action and response[
                        "next_player"
                    ] == (-1) ** (h + 1)
                    if a1.skipped:
                        assert (
                            response["root_value"] is None
                            and response["visit_probs"] == []
                            and response["sims_total"]
                            == response["blocks"]
                            == response["gpu_blocks"]
                            == 0
                        )
                    after = oracle(
                        dict(
                            cmd="move",
                            game=game,
                            moves=moves + [a1.action],
                            diagnostic_legal_only=True,
                        )
                    )
                    assert response["next_is_terminal"] == (
                        after.get("error_code") == "terminal_state"
                    ), (game, moves, after, response)
                    assert response["next_legal_count"] == len(
                        after.get("actions", [])
                    ), (
                        game,
                        moves,
                        after,
                        response,
                    )
                    if response["next_is_terminal"]:
                        lo_bound, hi_bound = next(
                            (lo, hi) for act, lo, hi in z if act == a1.action
                        )
                        assert (
                            lo_bound
                            == hi_bound
                            == response["next_outcome_p1"] * (-1) ** h
                        ), (
                            game,
                            moves,
                            response,
                        )
                    else:
                        assert response["next_outcome_p1"] == 0
                    stats.update(
                        positions=1,
                        intervals=len(z),
                        changed=int(a1.first != a1.action),
                        skip=int(a1.skipped),
                        terminal=int(response["next_is_terminal"]),
                        pass_move=int(
                            game.startswith("othello") and a1.action == cap - 1
                        ),
                        probes=len(a1.probes),
                    )
                    moves.append(rng.choice(z)[0])
                    try:
                        alpha.query(game, moves)
                    except ValueError as exc:
                        assert str(exc) == "terminal"
                        break
                else:
                    raise AssertionError("unterminated game")
            out["games"][game] = dict(stats)

    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
