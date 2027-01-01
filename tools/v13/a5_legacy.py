"""Paired A1@64 / alpha.4 CPU diagnostic, plus a fixed heterogeneous OO panel."""

import argparse
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

X1 = "08e179a2aef68675299498f1bb4a1a81bb400a59a4d490727a818bfc421063f0"
STOCK = "f8efca056bea76f8680b093f3305b964a6a916e7779a3228e01a7dd0a3cabe44"
TRACE = "8bbdae4ff51c865f87ec7cdd3a8a2e4089aca33878d5c18527210b5834d4a591"
G7 = "gomoku7"
OLD = "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
PINS = {
    "TR": "f1f75deead2010d4519c2ebd70ce9f412f1908bd350e44923dce1a0dfd9b20d3",
    "OO": "b01bfe49bb3d77127dca7d67fa023a16660a9dc7ccc8225c38209074439c4e4d",
}


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def ratio(x, y):
    if y == 0:
        return None
    return x / y


def verify_pair(items):
    check(len(items) == 2 and {r["seat"] for r in items} == {-1, 1}, "seats")
    for field in ("game", "initial", "seed", "opponent"):
        check(items[0][field] == items[1][field], "unpaired " + field)


def service(st, root, lane, model, exe):
    import torch
    from . import a3_ledger as l
    from .models_v13 import ReaderV13
    from .alpha_reader import Inference

    path, mid = l.check_file(root, "weights/" + model + ".pt")
    obs, oid = l.check_file(root, "weights/" + l.FAMILY[lane] + ".bin")
    net = ReaderV13()
    net.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
    )
    sock = Path(st.enter_context(TemporaryDirectory())) / "legacy"
    w = l.endpoint(st, sock, lane, l.probe(exe, lane), Inference(net.eval()), mid)
    s = st.enter_context(closing(l.PersistentServerV13(exe, env=l.ENV)))
    cfg = s.send(
        dict(
            cmd="configure_prod",
            lane=lane,
            gpu_spec="bin_io_fast_unix:" + str(sock),
            observer_path=str(obs),
            evaluator_path=str(path),
            require_evaluator=True,
            clear_cache=True,
        )
    )["response"]
    check(
        cfg.get("configured")
        and cfg["observer_sha256"] == oid
        and cfg["evaluator_sha256"] == mid,
        "configuration",
    )
    return s, w


def evaluate(servers, cache, solver, lane, moves, seed):
    from . import a3_ledger as l
    from .alpha_runtime import SUPPORTED

    t = perf_counter_ns()
    exact = cache.before(solver, lane, moves) if cache else None
    elapsed = perf_counter_ns() - t
    if exact:
        return dict(
            best=exact["action"],
            it=0,
            ec=0,
            rows=0,
            nb=0,
            wall_ms=elapsed / 1e6,
            exact=exact["exact"],
        )
    q = l.request(
        lane, moves, False, "veto" if lane in SUPPORTED else "off", seed, False
    )
    q["require_evaluator"] = True
    results = []
    for s, w in servers:
        check(
            s.send(dict(cmd="configure_prod", clear_cache=True))["response"][
                "configured"
            ],
            "cache reset",
        )
        i = len(w.done)
        packet = s.send(q, timeout_ms=10000)
        ans = packet["response"]
        check(
            ans.get("evaluator_loaded")
            and ans["clock"] == "virtual"
            and ans["blocks"] <= 4,
            str(ans)[:300],
        )
        results.append((ans, w.done[i:], packet["e2e_ns"]))
    (s, a, ns), (r, b, _) = results
    check(all(s[key] == r[key] for key in l.COMPARE), "trace diverged")
    check([x["payload"] for x in a] == [x["payload"] for x in b], "wire mismatch")
    bill = l.reconcile(r, b)["counts"]
    check(not r["late_dropped"] and not any(x["expired"] for x in a), "dropped work")
    return dict(
        best=s["chosen_idx"],
        uci=s["move_str"] if lane == "chess" else None,
        it=s["sims_total"],
        ec=bill["requested"],
        rows=bill["evaluated"],
        nb=bill["sent"],
        blocks=s["blocks"],
        wall_ms=(ns + elapsed) / 1e6,
    )


def game(k, op, i, seat, tr, oo, a1, solver, enc):
    import numpy as np
    from .a4_cost import ProofCache
    from .dev_learning import SELFPLAY_MAX_PLIES

    ids = list(op["indices"])
    moves = list(op["moves"])
    h = 8511000 + 1000 * i
    rows = []
    cache = ProofCache()
    while True:
        state = enc.read(k, ids)
        draw = (
            k == "gomoku15_omok"
            and len(ids) == 224
            and not state["legal"]
            and state["outcome_p1"] == 0
            and state["player"] == 1
        )
        if state["finished"] or draw:
            wdl = int(state["outcome_p1"]) * seat
            break
        if len(ids) >= SELFPLAY_MAX_PLIES[k]:
            wdl = None
            break
        actor = "TR" if state["player"] == seat else ("A1" if a1 else "OO")
        d = {}
        if a1:
            board = np.zeros(49, dtype=np.int8)
            board[ids[::2]] = 1
            board[ids[1::2]] = -1
            d["A1"] = a1.move(board, state["player"])
            check(not d["A1"].get("server_restart"), "restart")
        if actor == "TR" or a1:
            d["TR"] = evaluate(tr, cache, solver, k, moves, h + len(ids))
        if actor == "OO":
            d["OO"] = evaluate(oo, None, None, k, moves, h + len(ids))
        check(all(j["best"] in state["legal"] for j in d.values()), "illegal")
        pick = d[actor]
        ids.append(pick["best"])
        moves.append(pick["uci"] if k == "chess" else pick["best"])
        rows.append(
            dict(actor=actor, player=state["player"], legal=len(state["legal"]), **d)
        )
    return dict(
        game=k,
        initial=op["moves"],
        moves=moves,
        seat=seat,
        seed=h,
        opponent="A1" if a1 else "OO",
        wdl=wdl,
        rows=rows,
    )


def run(args):
    os.environ.update(
        QUARTZ_NO_COMPILE="1", QUARTZ_DISABLE_NN_CACHE="1", CUDA_VISIBLE_DEVICES=""
    )
    from scripts.p2 import p2bench as bench
    import torch
    from . import a3_runtime as r, dev_learning as learn

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    exe, sha4 = r.check_file(args.package, "bin/mcts_demo")
    check(sha4 == STOCK and sha(args.trace) == TRACE and sha(args.x1) == X1, "asset")
    check(sha(args.a1bin) == OLD, "legacy executable")
    for name, pin in PINS.items():
        check(sha(args.package / "weights" / (name + ".pt")) == pin, "reader")
    bench.MODELS["X1"] = (str(args.x1), X1)
    bench.RUST_BINARY = str(args.a1bin)
    p = (
        Path(__file__).resolve().parents[2]
        / "docs/research/quartz-alpha4-20270101/opens.json"
    )
    clock = json.loads(p.read_text())["clock"]
    bank = sorted(
        (a for a in bench.opening_bank() if a["split"] == "dev"), key=lambda x: x["sha"]
    )[:16]
    schedule = [
        (G7, [dict(moves=a["moves"], indices=a["moves"]) for a in bank], True)
    ] + [(k, clock[k][:1], False) for k in clock]
    with args.log.open("x") as raw, ExitStack() as stack:
        enc = stack.enter_context(closing(learn.PlanesEncoder(exe)))
        solver = r.solver(stack, args.package)
        for k, ops, legacy in schedule:
            with ExitStack() as st:
                tr = [service(st, args.package, k, "TR", b) for b in (exe, args.trace)]
                oo = (
                    None
                    if legacy
                    else [
                        service(st, args.package, k, "OO", b) for b in (exe, args.trace)
                    ]
                )
                a1 = (
                    st.enter_context(closing(bench.Side("A1@64", "X1")))
                    if legacy
                    else None
                )
                for i, op in enumerate(ops):
                    pair = []
                    for sign in (1, -1):
                        d = game(
                            k,
                            op,
                            i,
                            sign if i % 2 == 0 else -sign,
                            tr,
                            oo,
                            a1,
                            solver,
                            enc,
                        )
                        pair.append(d)
                        print(
                            k,
                            i,
                            d["opponent"],
                            d["seat"],
                            d["wdl"],
                            len(d["rows"]),
                            flush=True,
                        )
                    verify_pair(pair)
                    print(
                        json.dumps(
                            dict(
                                pair=pair,
                                manifest=a1.manifest_hash if legacy else None,
                                binary=sha(args.a1bin) if legacy else None,
                            ),
                            allow_nan=False,
                        ),
                        file=raw,
                        flush=True,
                    )


def winning(board, move, who):
    """Independent 7x7 four-in-a-row check, before writing move."""
    x, y = divmod(move, 7)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        n = 1
        for sign in (-1, 1):
            for j in range(1, 4):
                a, b = x + sign * dx * j, y + sign * dy * j
                if not (0 <= a < 7 and 0 <= b < 7 and board[7 * a + b] == who):
                    break
                n += 1
        if n >= 4:
            return True
    return False


def forced_three(board, action, who):
    """Check a nonterminal move preserves a win after every legal response."""
    child = board.copy()
    child[action] = who
    if 0 not in child:
        return False
    for j in range(49):
        if child[j]:
            continue
        if winning(child, j, -who):
            return False
        child[j] = -who
        if not any(not child[t] and winning(child, t, who) for t in range(49)):
            return False
        child[j] = 0
    return True


def audit_g7(g, delays=None):
    board = [0] * 49
    check(
        g["game"] == G7 and len(g["initial"]) == 2 and g["moves"][:2] == g["initial"],
        "opening",
    )
    check(len(g["rows"]) + 2 == len(g["moves"]), "turn count")
    result = None
    groups = []
    for n, m in enumerate(g["moves"]):
        check(
            type(m) is int and 0 <= m < 49 and board[m] == 0 and result is None, "move"
        )
        p = 1 if n % 2 == 0 else -1
        if n >= 2:
            d = g["rows"][n - 2]
            turn = "TR" if g["seat"] == p else "A1"
            check(
                d["actor"] == turn
                and d["player"] == p
                and d[turn]["best"] == m
                and d["legal"] == 49 - n,
                "actor",
            )
            for a in ("TR", "A1"):
                check(0 <= d[a]["best"] < 49 and not board[d[a]["best"]], "alternate")
            imm = any(not board[k] and winning(board, k, p) for k in range(49))
            groups.append("search" if d["TR"]["it"] else "bypass")
            if imm and not winning(board, d["TR"]["best"], p):
                check(forced_three(board, d["TR"]["best"], p), "missed immediate win")
                if delays is not None:
                    delays.append(turn)
        if winning(board, m, p):
            result = p * g["seat"]
        elif n == 48:
            result = 0
        board[m] = p
    check(result is not None and result == g["wdl"], "winner")
    return groups


def cost(rows, a, b, played=False):
    totals = {}
    for arm in (a, b):
        moves = [r[arm] for r in rows if not played or r["actor"] == arm]
        for t in moves:
            for k in ("it", "ec", "rows", "nb"):
                check(type(t[k]) is int and t[k] >= 0, "counter")
            check(
                0 <= t["nb"] <= t["rows"] <= t["ec"] and not t.get("server_restart"),
                "work",
            )
        sums = {
            k: sum(t[k] for t in moves) for k in ("it", "ec", "rows", "nb", "wall_ms")
        }
        totals[arm] = dict(
            moves=len(moves), nn_evals_per_move=ratio(sums["ec"], len(moves)), **sums
        )
    x, y = (totals[k]["nn_evals_per_move"] for k in (a, b))
    totals["ratio"] = None if None in (x, y) else ratio(x, y)
    return totals


def panel(pairs):
    games = [g for p in pairs for g in p]
    b = games[0]["opponent"]
    results = [g["wdl"] for g in games]
    check(
        all(v is None or (type(v) is int and v in (-1, 0, 1)) for v in results), "wdl"
    )
    points = results.count(1) + 0.5 * results.count(0)
    allrows = [r for g in games for r in g["rows"]]
    return dict(
        wdlc=[results.count(k) for k in (1, 0, -1, None)],
        score=[(points + x) / len(results) for x in (0, results.count(None))],
        played=cost(allrows, "TR", b, True),
    )


def summary(path):
    import numpy as np
    from scripts.p2 import p2bench as bench
    from .alpha_runtime import FAMILY

    p = (
        Path(__file__).resolve().parents[2]
        / "docs/research/quartz-alpha4-20270101/opens.json"
    )
    frozen = json.loads(p.read_text())["clock"]
    openings = sorted(
        (a for a in bench.opening_bank() if a["split"] == "dev"), key=lambda x: x["sha"]
    )[:16]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    check(len(records) == len(openings) + len(FAMILY), "incomplete")
    pairs = []
    by = {"search": [], "bypass": []}
    delays = []
    extra = {}
    for i, record in enumerate(records):
        pair = record["pair"]
        verify_pair(pair)
        g = pair[0]
        if i < 16:
            check(
                g["opponent"] == "A1"
                and g["initial"] == openings[i]["moves"]
                and g["seed"] == 8511000 + i * 1000,
                "wrong dev schedule",
            )
            check(
                record["manifest"] == "d7963b7859d8d84a" and record["binary"] == OLD,
                "legacy identity",
            )
            for game_record in pair:
                groups = audit_g7(game_record, delays)
                for r, gr in zip(game_record["rows"], groups, strict=True):
                    by[gr].append(r)
            pairs.append(pair)
        else:
            k = g["game"]
            check(
                k in FAMILY
                and k not in extra
                and g["opponent"] == "OO"
                and g["initial"] == frozen[k][0]["moves"]
                and g["seed"] == 8511000,
                "wrong suite",
            )
            extra[k] = panel([pair])
    check(set(extra) == set(FAMILY), "missing lane")
    score = np.array([sum(1 + g["wdl"] for g in pair) / 4 for pair in pairs])

    def money(pair):
        d = panel([pair])["played"]
        return [d[a][f] for a in ("TR", "A1") for f in ("ec", "moves")]

    work = np.array([money(pair) for pair in pairs])
    idx = np.random.default_rng(8510321).integers(
        0, len(pairs), size=(10000, len(pairs))
    )
    x, n, y, m = work[idx].sum(axis=1).T
    check(bool((n * m * y > 0).all()), "unidentified")
    return dict(
        scope="development only",
        formal_P2=False,
        slower_forced_wins=dict(
            executed=delays.count("TR"), counterfactual=delays.count("A1")
        ),
        log_sha256=sha(path),
        asset=X1,
        models=PINS,
        stock=STOCK,
        trace=TRACE,
        manifest=records[0]["manifest"],
        a1_binary=records[0]["binary"],
        openings=[x["moves"] for x in openings],
        legacy=panel(pairs),
        score_p05_p95=np.quantile(score[idx].mean(axis=1), [0.05, 0.95]).tolist(),
        cost_p05_p95=np.quantile(x * m / (n * y), [0.05, 0.95]).tolist(),
        same_roots={
            k: cost(rows, "TR", "A1")
            for k, rows in {"all": by["search"] + by["bypass"], **by}.items()
        },
        reference=extra,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", action="store_true")
    for name in ("package", "a1bin", "x1", "trace", "log"):
        p.add_argument("--" + name, type=Path, required=name == "log")
    args = p.parse_args()
    if args.report:
        print(json.dumps(summary(args.log), indent=2, allow_nan=False))
    else:
        if None in (args.package, args.a1bin, args.x1, args.trace):
            p.error("supply all assets")
        run(args)
