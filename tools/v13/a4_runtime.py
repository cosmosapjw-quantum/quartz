"""QUARTZ alpha.4. Optional proof reuse and deadline fallback for serial requests."""

import argparse
from contextlib import ExitStack
import json
import sys
from time import monotonic_ns
from .a3_runtime import (
    FAMILY,
    MODELS,
    ROOT,
    SUPPORTED,
    check_file,
    connect,
    eligible,
    finish,
    history,
    request,
    solver,
)
from .a4_cost import ProofCache
from .a4_fault import LegalProbe, guarded


def _send(srv, q, args, mode, oracle, probe, expected):
    if not srv.send(dict(cmd="configure_prod", clear_cache=True))["response"].get(
        "configured"
    ):
        raise RuntimeError("reset")
    if args.guard:
        start = monotonic_ns()
        legal = probe.read(args.game, q["moves"])
        out = guarded(srv, q, legal, started_ns=start, expected_evaluator=expected)
        out.update(model=None if out["fallback"] else args.model, exact=None)
        if out["fallback"]:
            return out
        r = out["response"]
    else:
        got = srv.send(q)
        r = got["response"]
        if "error" in r or "chosen_idx" not in r:
            raise ValueError(str(r))
        out = dict(
            model=args.model,
            response=r,
            client_ns=got["e2e_ns"],
            **finish(oracle if args.exact_endgame else None, args.game, q["moves"], r),
        )
    if mode != "off" and r.get("gq4", {}).get("mode") != mode:
        raise RuntimeError("gate")
    if args.model != "cpu" and not r.get("evaluator_loaded"):
        raise RuntimeError("network")
    return out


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
        help="solve small endings first and cache certified roots",
    )
    options.add_argument(
        "--exact-endgame", action="store_true", help="untimed post-search Rust proof"
    )
    p.add_argument(
        "--guard",
        action="store_true",
        help="prepare a legal fallback and retire failed CUDA sessions",
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--seed", type=int, default=7600021)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--moves", default="[]")
    g.add_argument("--stream", action="store_true")
    a = p.parse_args()
    if a.exact_endgame and a.game not in SUPPORTED:
        p.error("no solver for this game")
    if a.guard and (a.model == "cpu" or a.exact_endgame):
        p.error("--guard requires a CUDA model and excludes untimed --exact-endgame")
    mode = a.gate or ("veto" if a.game in SUPPORTED else "off")
    cache = ProofCache()
    with ExitStack() as st, ExitStack() as engine, ExitStack() as proofs:
        srv = oracle = probe = expected = None
        for line in sys.stdin if a.stream else [a.moves]:
            try:
                moves = history(a.game, json.loads(line))
                q = request(a.game, moves, a.model != "cpu", mode, a.seed, a.trace)
                needs_proof = (a.exact_first or a.exact_endgame) and eligible(
                    a.game, moves
                )
                if needs_proof and (oracle is None or oracle.poll() is not None):
                    proofs.close()
                    oracle = solver(proofs, ROOT)
                if a.exact_first and needs_proof:
                    try:
                        decision = cache.before(oracle, a.game, moves)
                    except (OSError, ValueError) as error:
                        cache.clear()
                        proofs.close()
                        oracle = None
                        raise ValueError("invalid proof request") from error
                else:
                    if srv is None:
                        if a.guard and probe is None:
                            binary, _ = check_file(ROOT, "bin/mcts_demo")
                            _, expected = check_file(ROOT, "weights/" + a.model + ".pt")
                            probe = st.enter_context(LegalProbe(binary))
                        srv = connect(
                            engine, ROOT, a.game, a.model, not a.reference, a.stat
                        )
                    decision = _send(srv, q, a, mode, oracle, probe, expected)
                print(json.dumps(decision, allow_nan=False), flush=True)
                if decision.get("restart"):
                    # Finish this line before teardown. Replace the complete service
                    # (including the GPU socket) lazily on the next search request.
                    srv = None
                    engine.close()
            except ValueError as e:
                if not a.stream:
                    p.error(str(e))
                print(json.dumps(dict(error=str(e))), flush=True)


if __name__ == "__main__":
    main()
