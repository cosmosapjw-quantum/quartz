"""QUARTZ alpha.3, 8 ms GPU requests or fixed CPU work. Optional post-search exact check."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic_ns
from .alpha_runtime import (
    ROOT,
    FAMILY,
    SUPPORTED,
    ENV,
    history,
    check_file,
    network,
    probe,
    request,
    PersistentServerV13,
)

MODELS = ("OO", "CC", "PR", "TR")
CAP = {
    "gravity_connect4": 42,
    "hex5": 25,
    "gomoku7": 49,
    "othello6": 36,
    "othello8": 64,
}


def eligible(game, moves):
    if game not in CAP:
        return False
    n = CAP[game]
    used = 4 + sum(a != n for a in moves) if game.startswith("othello") else len(moves)
    return 0 < n - used <= 8


def resolve(proposed, visits, table):
    scores = {
        i: v
        for i, v, w in table
        if v == w and type(v) is int and -1 <= v <= 1 and type(i) is int
    }
    if proposed not in scores or len(scores) != len(table):
        raise ValueError("unproved or illegal proposal")
    top = max(scores.values())
    p = dict(visits)
    return max(
        (i for i in scores if scores[i] == top),
        key=lambda i: (i == proposed, p.get(i, 0), -i),
    ), top - scores[proposed]


def solver(stack, root):
    path, _ = check_file(root, "bin/endings")
    proc = stack.enter_context(
        subprocess.Popen(
            [str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
    )
    stack.callback(proc.stdin.close)
    return proc


def before(proc, game, moves):
    """Return a proved decision with no synthetic visits."""
    start = monotonic_ns()
    history(game, moves)
    if not eligible(game, moves):
        return None
    print(game, *moves, file=proc.stdin, flush=True)
    count, table = json.loads(proc.stdout.readline())
    if not table or type(count) is not int or count <= 0:
        raise ValueError("missing proof")
    # Using the smallest legal index as a proposal breaks every optimal tie by index.
    action, _ = resolve(min(v[0] for v in table), [], table)
    value = next(lo for i, lo, _ in table if i == action)
    return dict(
        action=action,
        model=None,
        response=None,
        exact=dict(nodes=count, values=table, value=value, skipped_search=True),
        client_ns=monotonic_ns() - start,
    )


def finish(proc, game, moves, q):
    first = q["chosen_idx"]
    if proc is None or not eligible(game, moves):
        return dict(action=first, exact=None)
    start = monotonic_ns()
    print(game, *moves, file=proc.stdin, flush=True)
    count, table = json.loads(proc.stdout.readline())
    best, gain = resolve(first, q["visit_probs"], table)
    return dict(
        action=best,
        exact=dict(
            original=first,
            nodes=count,
            values=table,
            delta=gain,
            extra_ns=monotonic_ns() - start,
        ),
    )


def connect(stack, root, game, model, fast=True, stat=False):
    if model == "cpu":
        path, _ = check_file(root, "bin/mcts_demo")
        return stack.enter_context(closing(PersistentServerV13(path, env=ENV)))
    if model not in MODELS:
        raise ValueError("model")
    import torch
    from .worker_v13 import Worker170, SocketGpuServerV13, DEFAULT_BATCH_TIERS_173
    from .a3_worker import Captured

    binary, _ = check_file(root, "bin/mcts_demo")
    path, sha = check_file(root, "weights/" + model + ".pt")
    obs, osh = check_file(root, "weights/" + FAMILY[game] + ".bin")
    sock = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "worker.sock"
    with torch.inference_mode():
        worker = (Captured if fast else Worker170)(
            network(path, True),
            game,
            probe(binary, game),
            batch_tiers=DEFAULT_BATCH_TIERS_173,
        )
    stack.enter_context(
        closing(SocketGpuServerV13(worker, str(sock), int(sha[:16], 16), sha))
    )
    srv = stack.enter_context(closing(PersistentServerV13(binary, env=ENV)))
    cfg = srv.send(
        dict(
            cmd="configure_prod",
            lane=game,
            gpu_spec="bin_io_fast_unix:" + str(sock),
            observer_path="stat" if stat else str(obs),
            evaluator_path=str(path),
            require_evaluator=True,
            clear_cache=True,
        )
    )["response"]
    if (
        not cfg.get("configured")
        or cfg["evaluator_sha256"] != sha
        or cfg["observer_sha256"] != (None if stat else osh)
    ):
        raise RuntimeError("configuration mismatch")
    return srv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game", choices=FAMILY, default="gomoku7")
    p.add_argument("--model", choices=("cpu", *MODELS), default="cpu")
    p.add_argument("--gate", choices=("off", "proof", "veto"))
    p.add_argument(
        "--reference", action="store_true", help="use alpha.2 input transfers"
    )
    p.add_argument("--stat", action="store_true", help="disable neural observation")
    options = p.add_mutually_exclusive_group()
    options.add_argument(
        "--exact-first",
        action="store_true",
        help="solve small endings before loading the reader",
    )
    options.add_argument(
        "--exact-endgame",
        action="store_true",
        help="additional untimed Rust solve after reply on supported small endings",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--seed", type=int, default=7600021)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--moves", default="[]")
    g.add_argument("--stream", action="store_true")
    a = p.parse_args()
    if a.exact_endgame and a.game not in SUPPORTED:
        p.error("no solver for this game")
    mode = a.gate or ("veto" if a.game in SUPPORTED else "off")
    with ExitStack() as st:
        srv = None
        oracle = solver(st, ROOT) if a.exact_endgame else None
        for line in sys.stdin if a.stream else [a.moves]:
            try:
                moves = history(a.game, json.loads(line))
                q = request(a.game, moves, a.model != "cpu", mode, a.seed, a.trace)
                if a.exact_first and eligible(a.game, moves):
                    if oracle is None or oracle.poll() is not None:
                        oracle = solver(st, ROOT)
                    try:
                        decision = before(oracle, a.game, moves)
                    except (BrokenPipeError, ValueError) as error:
                        oracle = None
                        raise ValueError("invalid proof request") from error
                    print(json.dumps(decision, allow_nan=False), flush=True)
                    continue
                if srv is None:
                    srv = connect(st, ROOT, a.game, a.model, not a.reference, a.stat)
                if not srv.send(dict(cmd="configure_prod", clear_cache=True))[
                    "response"
                ].get("configured"):
                    raise RuntimeError("reset")
                got = srv.send(q)
                r = got["response"]
                if "error" in r or "chosen_idx" not in r:
                    raise ValueError(str(r))
                if mode != "off" and r.get("gq4", {}).get("mode") != mode:
                    raise RuntimeError("gate")
                if a.model != "cpu" and not r.get("evaluator_loaded"):
                    raise RuntimeError("network")
                print(
                    json.dumps(
                        dict(
                            model=a.model,
                            response=r,
                            client_ns=got["e2e_ns"],
                            **finish(
                                oracle if a.exact_endgame else None, a.game, moves, r
                            ),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
            except ValueError as e:
                if not a.stream:
                    p.error(str(e))
                print(json.dumps(dict(error=str(e))), flush=True)


if __name__ == "__main__":
    main()
