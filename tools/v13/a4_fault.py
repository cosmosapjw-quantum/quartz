"""Fail closed on an abandoned request to a dedicated serial engine.

Only the owner of the current request may consume that session's output.
A failed session is retired before returning and must never be retried.
"""

from contextlib import AbstractContextManager
import json
import os
from time import monotonic_ns

from .alpha_runtime import ENV, history
from .client_v13 import PersistentServerV13, ServerProtocolError

# The inherited v13 pipe client rounds each select wait up to 100 us.
# Leave its minimum wait for wake-up and return, inside the existing 8 ms.
MIN_WAIT_NS = 100_000


class LegalProbe(AbstractContextManager):
    """Persistent rule-only Rust oracle. Prepare the fallback before submitting work."""

    def __init__(self, binary):
        self.client = PersistentServerV13(
            binary, env=dict(ENV, QUARTZ_V12_RULES_PROBE="1")
        )

    def read(self, game, moves):
        q = dict(
            cmd="move",
            game=game,
            moves=history(game, moves),
            diagnostic_legal_only=True,
        )
        r = self.client.send(q)["response"]
        if r.get("lane") != game or not r.get("actions") or "error" in r:
            raise ValueError("no valid nonterminal root")
        legal = {a: label for a, (_, label) in r["actions"]}
        if len(legal) != len(r["actions"]) or not all(
            type(a) is int and a >= 0 and isinstance(s, str) for a, s in legal.items()
        ):
            raise ValueError("invalid legal actions")
        return legal

    def close(self):
        self.client.close()

    def __exit__(self, *args):
        self.close()


def _exchange(client, wire, cutoff):
    # A private request/reply pipe has no JSON generation ID. Never resubmit a
    # timed-out frame. Bound the write (large histories can exceed PIPE_BUF).
    fd = client.proc.stdin.fileno()
    blocking = os.get_blocking(fd)
    try:
        os.set_blocking(fd, False)
        client._write_all_deadline(wire, cutoff)
    finally:
        os.set_blocking(fd, blocking)
    return json.loads(client._readline_deadline(cutoff))


def guarded(srv, q, legal, *, fallback=None, started_ns=None, expected_evaluator=None):
    """One move against an already configured exclusive PersistentServerV13.

    The caller supplies current legal indices (or index to move string), a
    precomputed legal recommendation if available, and optionally the original
    monotonic request start. Include all per-move preparation in benchmarks.
    Close a marked session after returning the decision, before next request.
    """
    now = monotonic_ns()
    start = now if started_ns is None else started_ns
    if type(start) is not int or start < 0 or start > now:
        raise ValueError("invalid start")
    if srv.poisoned:
        raise ServerProtocolError("replace retired service")
    if (
        q.get("cmd") != "move"
        or q.get("budget_us") != 8000
        or q.get("budget_scope") != "request"
        or q.get("hard_budget") is not True
        or q.get("require_evaluator") is not True
    ):
        raise ValueError("requires an 8 ms timed evaluator request")
    history(q["game"], q["moves"])
    keys = tuple(legal)
    if (
        not keys
        or any(type(k) is not int or k < 0 for k in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("invalid legal actions")
    choice = min(keys) if fallback is None else fallback
    if type(choice) is not int or choice not in keys:
        raise ValueError("invalid fallback")
    deadline = start + q["budget_us"] * 1000
    cutoff = deadline - MIN_WAIT_NS

    def result(action, reason=None, response=None, submitted=False):
        restart = reason is not None and (submitted or reason == "unexpected_output")
        if restart:
            # No wait(), worker joins or process startup on the timed path.
            srv.poisoned = True
            try:
                srv.proc.kill()
            except OSError:
                pass
        elapsed = monotonic_ns() - start
        return dict(
            action=action,
            move_str=legal.get(action) if isinstance(legal, dict) else None,
            response=response,
            client_ns=elapsed,
            fallback=reason is not None,
            reason=reason,
            restart=restart,
            submitted=submitted,
            seq=srv.seq if submitted else None,
            overdue=elapsed > deadline - start,
        )

    wire = (json.dumps(q, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if monotonic_ns() >= cutoff:
        return result(choice, "exhausted")
    if srv._buf:
        return result(choice, "unexpected_output")
    srv.seq += 1
    try:
        reply = _exchange(srv, wire, cutoff)
    except TimeoutError:
        return result(choice, "timeout", submitted=True)
    except (OSError, ServerProtocolError, ValueError):
        return result(choice, "transport", submitted=True)
    if not isinstance(reply, dict) or "error" in reply:
        error = reply.get("error", "") if isinstance(reply, dict) else ""
        why = "correlation" if "correlation mismatch" in str(error) else "engine"
    elif type(reply.get("chosen_idx")) is not int or reply["chosen_idx"] not in keys:
        why = "illegal"
    elif (
        isinstance(legal, dict) and reply.get("move_str") != legal[reply["chosen_idx"]]
    ):
        why = "encoding"
    elif not reply.get("evaluator_loaded") or (
        expected_evaluator is not None
        and reply.get("evaluator_sha256") != expected_evaluator
    ):
        why = "evaluator"
    elif srv._buf:
        why = "extra_output"
    elif monotonic_ns() >= deadline:
        why = "late"
    else:
        return result(reply["chosen_idx"], response=reply, submitted=True)
    return result(choice, why, submitted=True)
