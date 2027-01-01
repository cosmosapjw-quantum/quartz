#!/usr/bin/env python3
"""Eight frozen TTT/OpenSpiel games; existing minimax and native APIs only."""

from pathlib import Path
import argparse, ast, collections, hashlib, json, os, sys, time, traceback
import generic_stateful_bench as native_glue
from generic_stateful_bench import Session, FrozenNet, RuleMismatch
from generic_bench import config, adapter
from common import D, OLD, ORUN, RUN, BIN, BASE, PY, sha, read, write, verify_inputs

OUT = RUN / "openspiel"
PLAN_PATH = D / "OPENSPIEL_PLAN.json"
ASSET = OLD.parent / "quartz_multigame_assets_20261130"
sys.path.append(str(ASSET / "venv/lib/python3.12/site-packages"))
import pyspiel

HELPER = OLD / "docs/research/quartz_origin150_direct_decision_20261204/external150.py"
ENGINES = (
    OLD / "docs/research/quartz_origin150_direct_decision_20261204/ENGINES150.json"
)
MODEL = ORUN / "models/tictactoe/1507/B.bin"
GENERIC_PLAN = RUN / "generic_stateful/PLAN.json"
GENERIC_PARITY = RUN / "generic_stateful/TRANSPORT_VALIDATION.json"
OPENINGS = [[0, 5], [2, 1]]
ARMS = ["baseline", "generic_meta23_subset"]
GAME_SECONDS = 60.0


def original_helpers():
    source = HELPER.read_text()
    module = ast.parse(source, filename=str(HELPER))
    nodes = [
        n
        for n in module.body
        if isinstance(n, ast.FunctionDef) and n.name in ("replay", "minimax")
    ]
    assert [n.name for n in nodes] == ["replay", "minimax"]
    # Execute the original function ASTs only. The old module's top-level
    # checkpoint imports, asset checks and main are deliberately not executed.
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(HELPER), "exec"), scope)
    return (
        scope["replay"],
        scope["minimax"],
        {
            n.name: hashlib.sha256(
                ast.get_source_segment(source, n).encode()
            ).hexdigest()
            for n in nodes
        },
    )


replay, minimax, HELPER_FUNCTION_HASHES = original_helpers()


def cells():
    return [
        dict(
            id=f"tictactoe_o{pair}_native_{'X' if first else 'O'}_{arm}",
            lane="tictactoe",
            opening_index=pair,
            opening=list(OPENINGS[pair]),
            opening_seed=15115000 + pair,
            native_first=first,
            arm=arm,
            native_iterations=16,
            total_ply_cap=9,
            wall_seconds=GAME_SECONDS,
        )
        for pair in range(2)
        for first in (True, False)
        for arm in ARMS
    ]


def plan():
    verify_inputs()
    eng = read(ENGINES)["external"]
    for key in ("open_spiel", "open_spiel_wheel"):
        assert sha(eng[key]["path"]) == eng[key]["sha256"]
    gp = read(GENERIC_PLAN)
    prior = []
    for job in gp["jobs"]:
        if job["lane"] == "tictactoe" and job["cap"] == 16:
            p = RUN / "generic_stateful" / (job["id"] + ".json")
            z = read(p)
            assert z["opening"] == OPENINGS[job["pair"]]
            prior.append(
                dict(path=str(p), sha256=sha(p), opening=z["opening"], job=job)
            )
    assert len(prior) == 4
    validation = read(GENERIC_PARITY)
    rows = [x for x in validation["rows"] if x["lane"] == "tictactoe"]
    assert len(rows) == 2 and all(
        x["status"] == "PASS" and x["byte_identical"] and x["max_abs_error"] == 0
        for x in rows
    )
    paths = [
        Path(__file__),
        D / "generic_stateful_bench.py",
        D / "generic_bench.py",
        D / "common.py",
        HELPER,
        ENGINES,
        MODEL,
        BIN,
        PY,
        Path(eng["open_spiel"]["path"]),
        Path(eng["open_spiel_wheel"]["path"]),
        Path(pyspiel.__file__),
        OLD / "quartz/qipc.py",
        OLD / "quartz/game_adapters.py",
        OLD / "quartz/training_catalog.py",
        OLD / "src/mcts/hetero139_nn.rs",
        OLD / "src/mcts_server.rs",
        OLD / "src/games/tictactoe.rs",
        GENERIC_PLAN,
        GENERIC_PARITY,
        ORUN / "train_tictactoe.jsonl",
    ] + [Path(x["path"]) for x in prior]
    locks = {str(p): sha(p) for p in paths}
    return dict(
        schema="quartz_interim150_openspiel_ttt_v1",
        frozen_source_commit=BASE,
        cells=cells(),
        games=8,
        locks=locks,
        plan_location=str(PLAN_PATH),
        output=str(OUT),
        arms={arm: config("tictactoe", 16, arm != "baseline") for arm in ARMS},
        opponent=dict(
            engine="OpenSpiel",
            version=pyspiel.__version__,
            game="tic_tac_toe",
            policy="Original external150.py exhaustive minimax values; choose smallest legal action among maximizers",
            helper=str(HELPER),
            helper_function_source_sha256=HELPER_FUNCTION_HASHES,
            helper_loading="Only the unchanged replay/minimax ASTs; no original module top-level side effects",
            budget="Complete finite TTT minimax tree at each opponent move; no resource-equality claim against16-iteration MCTS",
        ),
        environment=dict(
            python=str(PY),
            python_version=sys.version,
            assets_python=eng["open_spiel"]["path"],
            pyspiel_module=pyspiel.__file__,
            torch_version=native_glue.torch.__version__,
            numpy_version=native_glue.np.__version__,
            transport="P2 Python process with existing assets site-packages appended; no installation",
        ),
        model=dict(
            path=str(MODEL),
            sha256=sha(MODEL),
            scope="Same frozen Origin150 B1507 weights for both native arms",
        ),
        openings=dict(values=OPENINGS, existing_generic_receipts=prior),
        prior_transport_validation=dict(
            path=str(GENERIC_PARITY),
            sha256=sha(GENERIC_PARITY),
            rows=rows,
            assertion="Both native arms previously matched archived TTT native features byte-for-byte; threshold1e-6 unchanged",
        ),
        referee="OpenSpiel state and existing TicTacToeGameAdapter checked for legal actions, player, terminal and terminal returns; native session terminal-null checked on updates",
        native_transport="Existing normal native state-session from initial state; zero-iteration sequential replay/advance; fresh MCTS per cap16 decision",
        cost="All native physical NN rows/cpu/wall retained; search and zero-iteration transport separately counted. External minimax cpu/wall separate, exact tree node count not instrumented.",
        limits=dict(game_seconds=GAME_SECONDS, full_game_max_plies=9, threads=1),
        limitations=[
            "Eight fixed-opening stress games, not an independent promotion test or universal strength claim.",
            "The openings are exactly reused generic-panel openings; this adds an independent opponent, not new position coverage.",
            "Generic meta23 subset is not the full Gomoku7 C3LI root-certificate mechanism.",
            "Serial stdio and shared host preclude wall-time speed claims. Exhaustive oracle and MCTS budgets differ.",
            "No new neural training in this panel; separate panels provide fresh-training evidence.",
            "Timeout, protocol/rule disagreement and runtime failure remain unscored; no outcome-dependent retries.",
        ],
    )


def event(path, obj):
    with path.open("a") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


def agreement(state, local):
    terminal = bool(state.is_terminal())
    if terminal != local.is_terminal():
        raise RuleMismatch("OpenSpiel/local terminal disagreement")
    if list(state.legal_actions()) != local.legal_moves():
        raise RuleMismatch("OpenSpiel/local legal action disagreement")
    if terminal:
        if float(state.returns()[0]) != float(local.outcome_for_black()):
            raise RuleMismatch("OpenSpiel/local terminal return disagreement")
    elif state.current_player() != local.current_player():
        raise RuleMismatch("OpenSpiel/local player disagreement")
    return dict(
        terminal=terminal,
        legal=list(state.legal_actions()),
        current_player=int(state.current_player()),
        returns=list(state.returns()) if terminal else None,
    )


def run_one(cell, plan_sha):
    target = OUT / (cell["id"] + ".json")
    if target.exists():
        old = read(target)
        assert old["cell"] == cell and old["plan_sha"] == plan_sha
        return old
    start = time.perf_counter()
    deadline = start + GAME_SECONDS
    ss = None
    state = None
    local = None
    history = []
    moves = []
    checks = []
    external_cost = []
    trace = OUT / (cell["id"] + ".events.jsonl")
    out = dict(
        cell=cell,
        plan_sha=plan_sha,
        status="RUNNING",
        native_side_wdl=None,
        source_commit=BASE,
        model_sha=sha(MODEL),
        history=history,
        moves=moves,
        rule_checks=checks,
        native_colour="X/player0" if cell["native_first"] else "O/player1",
        referee="OpenSpiel 2.0.2 plus existing local TicTacToeGameAdapter",
        external_minimax_cost=external_cost,
    )

    def remaining():
        t = deadline - time.perf_counter()
        if t <= 0:
            raise TimeoutError("fixed60-second game deadline")
        return t

    try:
        game = pyspiel.load_game("tic_tac_toe")
        state = replay(game, [])
        local = adapter("tictactoe")
        ss = Session(
            FrozenNet(MODEL),
            OUT / (cell["id"] + ".native.stderr"),
            "tictactoe",
            cell["arm"] != "baseline",
        )
        initial = ss.open_state(remaining())
        if initial is None:
            raise RuleMismatch("native TTT starts terminal")
        for action in cell["opening"]:
            checks.append(agreement(state, local))
            if action not in state.legal_actions():
                raise RuleMismatch("frozen opening illegal")
            state.apply_action(action)
            local.apply_move(action)
            history.append(action)
            response = ss.step(remaining(), action=action)
            if (response is None) != state.is_terminal():
                raise RuleMismatch(
                    "native/OpenSpiel terminal disagreement during opening"
                )
            event(
                trace,
                dict(
                    kind="opening",
                    action=action,
                    history=list(history),
                    native_cost=ss.last_cost,
                ),
            )
        assert not state.is_terminal()
        while not state.is_terminal() and len(history) < cell["total_ply_cap"]:
            remaining()
            checks.append(agreement(state, local))
            native_turn = (state.current_player() == 0) == cell["native_first"]
            rec = dict(
                ply=len(history),
                player=int(state.current_player()),
                native=native_turn,
                legal=list(state.legal_actions()),
            )
            out["pending_attempt"] = dict(rec)
            event(trace, dict(kind="start_attempt", **rec))
            if native_turn:
                previous = ss.last_cost.get("first_eval")
                result = ss.step(remaining(), iters=16)
                if result is None:
                    raise RuleMismatch("native search terminal while OpenSpiel active")
                rec.update(native_result=result, native_search_cost=ss.last_cost)
                action = int(result["best_move"])
                first = ss.last_cost.get("first_eval")
                rec["root_replay_feature_match"] = (
                    None
                    if previous is None or first is None
                    else previous["native_feature_sha"] == first["native_feature_sha"]
                )
                if rec["root_replay_feature_match"] is False:
                    raise RuleMismatch("native query/replay root feature mismatch")
                rec["physical_logical_match"] = (
                    result.get("evaluator_calls") == ss.last_cost["physical_nn_rows"]
                )
                if not rec["physical_logical_match"]:
                    raise RuntimeError(
                        "native NN physical/logical accounting disagreement"
                    )
            else:
                t = time.perf_counter()
                cpu = time.process_time()
                values = minimax(state)
                cost = dict(
                    wall_seconds=time.perf_counter() - t,
                    cpu_seconds=time.process_time() - cpu,
                )
                external_cost.append(cost)
                legal = list(state.legal_actions())
                assert values is not None and len(values) == len(legal)
                best = max(values)
                optimal = [int(a) for a, v in zip(legal, values) if v == best]
                action = min(optimal)
                rec.update(
                    original_minimax_values={
                        str(a): int(v) for a, v in zip(legal, values)
                    },
                    optimal_actions=optimal,
                    chosen_value=int(best),
                    external_cost=cost,
                )
            rec["action"] = action
            if action not in state.legal_actions():
                raise RuleMismatch("selected action illegal in OpenSpiel")
            moves.append(rec)
            out.pop("pending_attempt", None)
            event(trace, dict(kind="selected_move", **rec))
            state.apply_action(action)
            local.apply_move(action)
            history.append(action)
            checks.append(agreement(state, local))
            response = ss.step(remaining(), action=action)
            rec["native_update_cost"] = ss.last_cost
            rec["native_terminal_agreement"] = (response is None) == state.is_terminal()
            if not rec["native_terminal_agreement"]:
                raise RuleMismatch("native/OpenSpiel terminal disagreement after move")
            event(
                trace,
                dict(
                    kind="applied_move",
                    action=action,
                    history=list(history),
                    terminal=state.is_terminal(),
                    native_update_cost=ss.last_cost,
                ),
            )
        if state.is_terminal():
            returns = [float(x) for x in state.returns()]
            out.update(
                status="TERMINAL",
                terminal=True,
                returns=returns,
                native_side_wdl=returns[0 if cell["native_first"] else 1],
            )
        else:
            out.update(status="CENSORED_PLY", terminal=False)
    except TimeoutError as exc:
        out.update(
            status="CENSORED_TIME", error=repr(exc), traceback=traceback.format_exc()
        )
    except RuleMismatch as exc:
        out.update(
            status="RULE_INCOMPATIBLE",
            error=repr(exc),
            traceback=traceback.format_exc(),
        )
    except Exception as exc:
        out.update(
            status="EXECUTION_FAILED", error=repr(exc), traceback=traceback.format_exc()
        )
    finally:
        if state is not None:
            out["final_openspiel_state"] = str(state)
        if local is not None:
            out["final_local_board"] = list(local._board)
        if ss:
            out["native_costs"] = ss.costs()
            out["native_cost_events"] = ss.events
            out["native_physical_rows_total"] = ss.rows
            ss.close()
        out["wall_seconds"] = time.perf_counter() - start
        out["model_unchanged"] = sha(MODEL) == out["model_sha"]
    assert out["model_unchanged"]
    write(target, out)
    print(
        "OPENSPIEL_GAME",
        cell["id"],
        out["status"],
        out["native_side_wdl"],
        len(history),
        flush=True,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plan-sha")
    args = ap.parse_args()
    if args.plan:
        p = plan()
        if PLAN_PATH.exists():
            assert read(PLAN_PATH) == p
        else:
            write(PLAN_PATH, p)
        print(
            json.dumps(
                dict(
                    plan=str(PLAN_PATH),
                    sha256=sha(PLAN_PATH),
                    cells=len(p["cells"]),
                    pyspiel_version=pyspiel.__version__,
                    openings=OPENINGS,
                ),
                indent=2,
            )
        )
        return
    if not args.run or not args.plan_sha:
        raise SystemExit("Use --plan; parent publishes; then --run --plan-sha HASH")
    assert sha(PLAN_PATH) == args.plan_sha
    p = read(PLAN_PATH)
    for path, h in p["locks"].items():
        assert sha(path) == h, ("INPUT_CHANGED", path)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [run_one(c, args.plan_sha) for c in p["cells"]]
    for path, h in p["locks"].items():
        assert sha(path) == h, ("INPUT_CHANGED_AFTER_RUN", path)
    summary = dict(
        plan_sha=args.plan_sha,
        planned_games=8,
        result_receipts=len(rows),
        statuses=dict(collections.Counter(x["status"] for x in rows)),
        scored_native_wdl=dict(
            collections.Counter(
                str(x["native_side_wdl"])
                for x in rows
                if x["native_side_wdl"] is not None
            )
        ),
        by_arm={
            arm: dict(
                statuses=dict(
                    collections.Counter(
                        x["status"] for x in rows if x["cell"]["arm"] == arm
                    )
                ),
                scored_wdl=dict(
                    collections.Counter(
                        str(x["native_side_wdl"])
                        for x in rows
                        if x["cell"]["arm"] == arm and x["native_side_wdl"] is not None
                    )
                ),
            )
            for arm in ARMS
        },
        receipts=[
            dict(
                id=x["cell"]["id"],
                path=str(OUT / (x["cell"]["id"] + ".json")),
                sha256=sha(OUT / (x["cell"]["id"] + ".json")),
            )
            for x in rows
        ],
        limitations=p["limitations"],
    )
    write(OUT / "SUMMARY.json", summary)
    print(
        "OPENSPIEL_SUMMARY",
        json.dumps(summary["statuses"]),
        json.dumps(summary["by_arm"]),
        flush=True,
    )


if __name__ == "__main__":
    main()
