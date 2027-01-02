"""A9 UCI launcher wrapping A7's hardened clock session with A9 tactical facts."""

from contextlib import ExitStack, redirect_stdout
import os
import sys
from unittest.mock import patch

from . import a6_uci as base, a7_uci as uci7
from .dev_cost import digest


class A9Native(base.Native):
    """Native UCI backend using game-agnostic A9 tactical & draw-claim facts."""

    def search(self, board, clock):
        from . import a6_play as play
        from .a6_rules import index

        moves = [m.uci() for m in board.move_stack]
        ids = [index(m) for m in board.move_stack]
        state = self.enc.read("chess", ids)
        base._check(
            play.c.outcome(board, state) is None
            and state["player"] == (1 if board.turn else -1),
            "Rust and python disagree on terminal state or side",
        )
        table = self.rules.read("chess", moves)
        play.c.legal(board, table, state["legal"])
        base._check(
            table == {index(m): m.uci() for m in board.legal_moves},
            "action map disagreement",
        )
        request = play.d.request(
            "chess", moves, play.d.A, 9300000 + len(ids), True, clock
        )
        if clock == "virtual":
            request["virtual_clock_blocks"] = 4
        request["claim_draw_policy"] = True
        request["certify_tactical_facts"] = True
        result = play.c.arena.c.c.play.send(self.service, request)
        reply = result["response"]
        token = base.check_result(
            board, reply, clock, self.model, self.observer, play.d.A, table
        )
        fact = reply.get("tactical_fact") or {}
        info = (
            f"clock {clock} blocks {reply['blocks']} sims {reply['sims_total']} "
            f"rust_client_ns {result['e2e_ns']} deadline_miss {reply.get('request_deadline_miss', 'na')} "
            f"fact {fact.get('kind')} claim_draw {fact.get('claim_draw')}"
        )
        return token, info


def main():
    from . import a6_field, a6_play as play

    asset = base.credentials(
        os.getenv("QUARTZ_A9_WEIGHTS"), os.getenv("QUARTZ_A9_SHA256")
    )
    binary = base.credentials(
        os.getenv("QUARTZ_A9_BINARY"), os.getenv("QUARTZ_A9_BINARY_SHA256")
    )

    def audited_binary():
        if binary is None:
            from .a9_cycle import binary as default_binary

            return default_binary()
        base._check(digest(binary[0]) == binary[1], "engine SHA mismatch")
        return binary[0]

    with (
        redirect_stdout(sys.stderr),
        ExitStack() as stack,
        patch.object(play, "binary", audited_binary),
    ):

        def factory():
            engine = A9Native(stack, asset or a6_field.latest()[1]["child"])
            engine.rules = uci7.ChessProbe(engine.rules)
            return engine

        uci7.serve(sys.stdin, sys.__stdout__, factory)


if __name__ == "__main__":
    main()
