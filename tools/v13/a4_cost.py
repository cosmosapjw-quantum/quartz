"""Exact-root reuse for a serial, verified Rust endings process (stdlib only).

The full history is part of every lookup. Board-only transpositions, model scores,
depth-limited bounds and incomplete work never enter the cache. The executable
verified by a3_runtime.solver is trusted for legality and action completeness.
"""

from collections import OrderedDict
import json
from time import monotonic_ns
from . import a3_runtime as rt
from .alpha_runtime import CAP as ACTION_CAP

# A structural storage cap of two plies per square of the largest supported
# board, including forced passes. It only controls eviction, never the action.
LIMIT = 2 * max(rt.CAP.values())


def _key(game, moves):
    return ("gq4/endings-v1", game, 1 if len(moves) % 2 == 0 else -1, tuple(moves))


def _solve(proc, game, moves):
    # Emit one complete request, avoiding one write per history element.
    proc.stdin.write(game + " " + " ".join(map(str, moves)) + "\n")
    proc.stdin.flush()
    try:
        nodes, table = json.loads(proc.stdout.readline())
        if type(nodes) is not int or nodes <= 0 or type(table) is not list or not table:
            raise ValueError("empty proof")
        best, action, seen = -2, None, 0
        limit = ACTION_CAP[game]
        values = []
        for a, lo, hi in table:
            if (
                type(a) is not int
                or not 0 <= a < limit
                or seen & (1 << a)
                or type(lo) is not int
                or type(hi) is not int
                or lo != hi
                or not -1 <= lo <= 1
            ):
                raise ValueError("uncertified root")
            seen |= 1 << a
            values.append((a, lo, hi))
            if lo > best or (lo == best and a < action):
                best, action = lo, a
        return action, best, nodes, tuple(values)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid root proof") from error


class ProofCache:
    """One instance per serial stream. Reset at game boundaries in arenas."""

    def __init__(self):
        self._proc = None
        self._proofs = OrderedDict()

    def clear(self):
        self._proofs.clear()
        self._proc = None

    def before(self, proc, game, moves):
        start = monotonic_ns()
        rt.history(game, moves)
        if not rt.eligible(game, moves):
            return None
        if proc is None:
            raise ValueError("missing endings solver")
        if proc is not self._proc:
            self.clear()
            self._proc = proc
        key = _key(game, moves)
        proof = self._proofs.get(key)
        hit = proof is not None
        if hit:
            self._proofs.move_to_end(key)
        else:
            # The caller must retire a failed connection as in a3_runtime.main.
            # Take the exact input from the immutable key on a miss.
            proof = _solve(proc, game, key[-1])
            self._proofs[key] = proof
            if len(self._proofs) > LIMIT:
                self._proofs.popitem(last=False)
        action, value, nodes, values = proof
        return dict(
            action=action,
            model=None,
            response=None,
            exact=dict(
                nodes=0 if hit else nodes,
                source_nodes=nodes,
                values=[list(row) for row in values],
                value=value,
                skipped_search=True,
                cache_hit=hit,
            ),
            client_ns=monotonic_ns() - start,
        )
