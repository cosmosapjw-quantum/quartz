#!/usr/bin/env python3
"""Frozen stateful sensitivity panel; benchmark transport only, no engine changes.

The v1 stateless panel is retained as a history-truncated diagnostic. This panel
replays each exact old opening into two existing native sessions and uses fresh
MCTS per query. All arms here use the generic meta23 subset, including Gomoku7.
"""

from generic_bench import *
import generic_bench as legacy

OUT = RUN / "generic_stateful"
PARITY_LANES = [lane for lane in LANES if lane != "chess960"]
PARITY_ATOL = 1e-6
LIMITS = {
    "scope": "Duplicated fixed-panel sensitivity after native-history transport repair; no new prospective independent states.",
    "candidate": "generic_meta23_subset for ALL lanes, including Gomoku7; normal sessions bypass the full Gomoku7 root certificate.",
    "state": "Normal native session from true initial state; sequential native apply_action_idx; fresh MctsEngine per query, no retained tree.",
    "cost": "All physical NN rows counted; open/replay/update iters0 root callbacks are transport overhead, separately reported from decision-search rows.",
    "referee": "Existing local board adapters; native chess_state/chess_apply for Chess. Native session has no direct terminal WDL receipt.",
    "gomoku_rules": "Omok/Renju adapter validates occupancy/outcome only. Forbidden moves come from native search; independent forbidden-rule oracle unavailable.",
    "go_rules": "Native persistent history retained. Existing Go adapter is the referee; a rejected native action is RULE_INCOMPATIBLE, never substituted.",
    "chess_policy": "Dense policy QIPC does not divide duplicated legal action ids by typed-move multiplicity as direct SmallNet does. Same-weight transport variant for both arms.",
    "chess_action": "Selected or opening action must uniquely map to one legal UCI; ambiguity is RULE_INCOMPATIBLE. No typed-action engine rewrite.",
    "clock": "Shared-host wall time is diagnostic; 60-second deadline includes session setup, replay and transport overhead.",
    "statistics": "Two opening clusters per lane, colors swapped, caps16/32 share openings. No iid144-game or 18-independent-family claim.",
}


class RuleMismatch(RuntimeError):
    pass


class Session(Server):
    def __init__(self, model, stderr_path, lane, candidate):
        super().__init__(model, stderr_path)
        self.lane, self.candidate = lane, candidate
        self.session_id = None
        self.events = []

    def call(self, request, timeout, phase, op):
        try:
            return super().request(request, timeout)
        finally:
            self.events.append(dict(phase=phase, op=op, cost=self.last_cost))

    def open_state(self, timeout):
        req = config(self.lane, 0, self.candidate)
        initial = {"chess960_index": 137} if self.lane == "chess960" else {}
        req.update(cmd="search_nn_multi_session_open", jobs=[initial], iters=0)
        z = self.call(req, timeout, "transport", "open")
        self.session_id = z["session_id"]
        if len(z["results"]) != 1:
            raise RuntimeError("unexpected native session result count")
        return z["results"][0]

    def step(self, timeout, action=None, iters=0):
        if self.session_id is None:
            raise RuntimeError("native session not opened")
        req = dict(
            cmd="search_nn_multi_engine_session_step",
            session_id=self.session_id,
            iters=iters,
            updates=[] if action is None else [{"action": int(action)}],
        )
        try:
            z = self.call(
                req,
                timeout,
                "search" if iters else "transport",
                "query" if action is None else "advance",
            )
        except RuntimeError as exc:
            if "invalid action" in str(exc):
                raise RuleMismatch(str(exc)) from exc
            raise
        if z["session_id"] != self.session_id or len(z["results"]) != 1:
            raise RuntimeError("native session identity/count mismatch")
        result = z["results"][0]
        if result is not None and result.get("error"):
            raise RuleMismatch(str(result))
        return result

    def costs(self):
        fields = (
            "wall_seconds",
            "python_cpu_seconds",
            "server_cpu_seconds",
            "physical_nn_rows",
            "physical_nn_batches",
        )
        out = {
            p: {
                k: sum(e["cost"].get(k, 0) for e in self.events if e["phase"] == p)
                for k in fields
            }
            for p in ("search", "transport", "referee")
        }
        out["total"] = {
            k: sum(out[p][k] for p in ("search", "transport", "referee"))
            for k in fields
        }
        out["physical_rows_accounted"] = out["total"]["physical_nn_rows"] == self.rows
        return out


def horizon(lane):
    return (
        256
        if lane.startswith(("go9_", "go13_", "go19_", "chess"))
        else 10
        if lane == "tictactoe"
        else 50
        if lane == "gomoku7"
        else 226
    )


def plan():
    locks = {
        str(p): sha(p)
        for p in (
            Path(__file__),
            Path(legacy.__file__),
            D / "common.py",
            BIN,
            OLD / "quartz/qipc.py",
            OLD / "quartz/game_adapters.py",
            OLD / "quartz/training_catalog.py",
            OLD / "src/mcts/hetero139_nn.rs",
            OLD / "src/mcts_server.rs",
        )
    }
    for lane in LANES:
        p = ORUN / "models" / lane / "1507" / "B.bin"
        locks[str(p)] = sha(p)
    for lane in PARITY_LANES:
        p = ORUN / f"train_{lane}.jsonl"
        locks[str(p)] = sha(p)
    prior = RUN / "generic" / "PLAN.json"
    return dict(
        schema="quartz_interim150_generic_stateful_v2",
        source=BASE,
        binary=str(BIN),
        script_sha=sha(__file__),
        locks=locks,
        games=len(jobs()),
        jobs=jobs(),
        caps=CAPS,
        pairs=OPENING_PAIRS,
        game_seconds=GAME_SECONDS,
        candidate_scope="generic_meta23_subset",
        baseline="frozen search_profile baseline; shared substrate/default exact-terminal settings",
        evaluator="Frozen Origin150 B1507 SmallNet, shared on both sides; native history-preserving encoder -> signed256 hash -> frozen MLP -> dense QIPC",
        transport=dict(
            open="search_nn_multi_session_open",
            step="search_nn_multi_engine_session_step",
            initial_jobs="empty initial state; Chess960 index137",
            replay_iterations=0,
            fresh_mcts=True,
        ),
        openings="Exactly legacy generic jobs/seeds and legal random opening generation, replayed in both native sessions; two initial plies for TTT, four elsewhere.",
        paired_with_v1=dict(
            plan=str(prior),
            plan_sha=sha(prior) if prior.exists() else None,
            interpretation="Same frozen panel, history-restored transport sensitivity; v1 retained as diagnostic.",
        ),
        parity=dict(
            lanes=PARITY_LANES,
            arms=["candidate", "baseline"],
            sample="First frozen Origin150 train_lane.jsonl row; full stored history replay from initial native state",
            iterations=1,
            absolute_tolerance=PARITY_ATOL,
            relative_tolerance=0,
            float32_byte_identity_reported=True,
            prerequisites_for_games=True,
        ),
        lanes={
            lane: dict(
                model=str(ORUN / "models" / lane / "1507" / "B.bin"),
                model_sha=sha(ORUN / "models" / lane / "1507" / "B.bin"),
                candidate_cfg=config(lane, 16, True),
                baseline_cfg=config(lane, 16, False),
                horizon=horizon(lane),
            )
            for lane in LANES
        },
        limitations=LIMITS,
    )


def lock_plan():
    verify_inputs()
    p = plan()
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "PLAN.json"
    if dest.exists():
        if read(dest) != p:
            raise RuntimeError("stateful panel plan changed after freeze")
    else:
        write(dest, p)
    return p


def validate_transport(p):
    dest = OUT / "TRANSPORT_VALIDATION.json"
    if dest.exists():
        z = read(dest)
        if z.get("plan_sha") != sha(OUT / "PLAN.json"):
            raise RuntimeError("stale transport validation identity")
        return z
    rows = []
    for lane in PARITY_LANES:
        source = ORUN / f"train_{lane}.jsonl"
        with source.open() as f:
            sample = json.loads(next(f))
        want = np.asarray(sample["x"], dtype=np.float32)
        for candidate in (True, False):
            arm = "candidate" if candidate else "baseline"
            net = FrozenNet(ORUN / "models" / lane / "1507" / "B.bin")
            ss = Session(net, OUT / f"parity_{lane}_{arm}.stderr", lane, candidate)
            r = dict(
                lane=lane,
                arm=arm,
                sample_file=str(source),
                sample_sha=sha(source),
                family=sample.get("family"),
                history=sample["history"],
                expected_projected256_sha=hashlib.sha256(
                    want.astype("<f4").tobytes()
                ).hexdigest(),
            )
            deadline = time.perf_counter() + 60.0
            try:
                ss.open_state(max(0.001, deadline - time.perf_counter()))
                for action in sample["history"]:
                    ss.step(max(0.001, deadline - time.perf_counter()), action=action)
                ss.step(max(0.001, deadline - time.perf_counter()), iters=1)
                first = ss.last_cost["first_eval"]
                if first is None:
                    raise RuntimeError("no root evaluator callback in parity query")
                got = np.asarray(first["projected256"], dtype=np.float32)
                err = float(np.max(np.abs(want - got)))
                r.update(
                    max_abs_error=err,
                    within_original_tolerance=bool(
                        np.allclose(got, want, atol=PARITY_ATOL, rtol=0)
                    ),
                    byte_identical=got.astype("<f4").tobytes()
                    == want.astype("<f4").tobytes(),
                    actual_projected256_sha=hashlib.sha256(
                        got.astype("<f4").tobytes()
                    ).hexdigest(),
                    first_eval=first,
                    status="PASS" if err <= PARITY_ATOL else "FAIL",
                )
            except Exception as exc:
                r.update(
                    status="FAIL", error=repr(exc), traceback=traceback.format_exc()
                )
            finally:
                r["costs"] = ss.costs()
                ss.close()
            rows.append(r)
            print(
                "PARITY",
                lane,
                arm,
                r["status"],
                r.get("max_abs_error"),
                r.get("byte_identical"),
                flush=True,
            )
    out = dict(
        plan_sha=sha(OUT / "PLAN.json"),
        rows=rows,
        passed=all(r["status"] == "PASS" for r in rows),
        all_byte_identical=all(r.get("byte_identical", False) for r in rows),
        status="PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL",
        note="Finite archived-root transport assertion only; no universal encoder or evaluator equivalence theorem.",
    )
    write(dest, out)
    return out


def unique_chess_action(state, uci, expected=None):
    if uci not in state["legal_moves"]:
        raise RuleMismatch("native selected UCI not legal in native referee")
    ids = [
        int(a) for m, a in zip(state["legal_moves"], state["legal_actions"]) if m == uci
    ]
    if len(ids) != 1:
        raise RuleMismatch("native referee UCI/action list ambiguous")
    action = ids[0]
    if expected is not None and action != expected:
        raise RuleMismatch("native selected UCI/action mismatch")
    if sum(int(a) == action for a in state["legal_actions"]) != 1:
        raise RuleMismatch(f"typed Chess action alias unresolved: {uci} -> {action}")
    return action


def play(job):
    lane, cap = job["lane"], job["cap"]
    modelpath = ORUN / "models" / lane / "1507" / "B.bin"
    modelhash = sha(modelpath)
    net = FrozenNet(modelpath)
    start = time.perf_counter()
    deadline = start + GAME_SECONDS
    ss = {}
    moves = []
    opening = []
    syncs = []
    chess = lane.startswith("chess")
    out = dict(
        job=job,
        source=BASE,
        binary_sha=sha(BIN),
        script_sha=sha(__file__),
        model=str(modelpath),
        model_sha=modelhash,
        candidate_scope="generic_meta23_subset",
        transport="native_stateful_normal_session_fresh_mcts",
        transport_alias_variant=chess,
        status="RUNNING",
        candidate_wdl=None,
        moves=moves,
        opening=opening,
        syncs=syncs,
        referee="native_chess" if chess else "existing_local_adapter",
    )

    def remaining():
        t = deadline - time.perf_counter()
        if t <= 0:
            raise TimeoutError("fixed 60-second game deadline")
        return t

    def synced(label):
        a, b = (ss[k].last_cost.get("first_eval") for k in ("X", "Y"))
        agree = (a is None and b is None) or (
            a is not None
            and b is not None
            and a["native_feature_sha"] == b["native_feature_sha"]
        )
        syncs.append(
            dict(
                after=label,
                root_native_features_equal=agree,
                sha_X=None if a is None else a["native_feature_sha"],
                sha_Y=None if b is None else b["native_feature_sha"],
            )
        )
        if not agree:
            raise RuleMismatch(
                "two native sessions disagree on replayed root encoder state"
            )

    def advance(action, label):
        for side in ("X", "Y"):
            ss[side].step(remaining(), action=action)
        synced(label)

    try:
        for side in ("X", "Y"):
            ss[side] = Session(
                net, OUT / (job["id"] + f".{side}.stderr"), lane, side == "X"
            )
            ss[side].open_state(remaining())
        synced("initial")
        rng = random.Random(job["opening_seed"])
        if chess:
            req = dict(cmd="chess_state", game=lane)
            if lane == "chess960":
                req["chess960_index"] = 137
            state = ss["X"].call(req, remaining(), "referee", "initial")
            for k in range(4):
                if state["terminal"]:
                    raise RuleMismatch("terminal fixed opening")
                uci = rng.choice(sorted(state["legal_moves"]))
                action = unique_chess_action(state, uci)
                nxt = ss["X"].call(
                    dict(cmd="chess_apply", move_uci=uci, **chess_payload(state, lane)),
                    remaining(),
                    "referee",
                    "opening",
                )
                opening.append(uci)
                advance(action, f"opening_{k}")
                state = nxt
        else:
            g = adapter(lane)
            for k in range(2 if lane == "tictactoe" else 4):
                if g.is_terminal():
                    raise RuleMismatch("terminal fixed opening")
                a = rng.choice([a for a in g.legal_moves() if a < len(g._board)])
                opening.append(int(a))
                g.apply_move(a)
                advance(a, f"opening_{k}")
        out["initial_state"] = chess_payload(state, lane) if chess else state_payload(g)
        out["opening_sha"] = hashlib.sha256(
            json.dumps(out["initial_state"], sort_keys=True).encode()
        ).hexdigest()
        while len(moves) + len(opening) < horizon(lane):
            terminal = bool(state["terminal"]) if chess else g.is_terminal()
            v = (
                (state["outcome_white"] if chess else g.outcome_for_black())
                if terminal
                else None
            )
            if terminal:
                out.update(
                    status="COMPLETED" if v is not None else "VOID",
                    terminal=True,
                    candidate_wdl=None
                    if v is None
                    else v * (1 if job["candidate_first"] else -1),
                )
                break
            player = (
                (1 if state["side_to_move"] == "w" else -1) if chess else int(g._player)
            )
            side = "X" if ((player == 1) == job["candidate_first"]) else "Y"
            rec = dict(ply=len(opening) + len(moves), side=side, player=player)
            previous = ss[side].last_cost.get("first_eval")
            try:
                result = ss[side].step(remaining(), iters=cap)
            except Exception:
                rec.update(cost=ss[side].last_cost, search_failed=True)
                moves.append(rec)
                raise
            rec["cost"] = ss[side].last_cost
            if result is None:
                raise RuleMismatch("native session terminal while referee nonterminal")
            best = int(result.get("best_move", -1))
            rec.update(
                best=best,
                iterations=result.get("iterations"),
                evaluator_calls=result.get("evaluator_calls"),
                stop=result.get("stop_reason"),
                value=result.get("value"),
                meta=result.get("meta"),
                realized_budget=result.get("realized_budget"),
                search_manifest=result.get("search_manifest"),
                policy_sha=hashlib.sha256(
                    json.dumps(result.get("policy"), sort_keys=True).encode()
                ).hexdigest(),
            )
            rec["physical_logical_match"] = (
                rec["evaluator_calls"] == rec["cost"]["physical_nn_rows"]
            )
            first = rec["cost"].get("first_eval")
            rec["root_replay_feature_match"] = (
                None
                if previous is None or first is None
                else previous["native_feature_sha"] == first["native_feature_sha"]
            )
            moves.append(rec)
            if rec["root_replay_feature_match"] is False:
                raise RuleMismatch(
                    "query root encoder differs from previous native replay root"
                )
            if chess:
                uci = result.get("best_move_uci", "")
                rec["uci"] = uci
                rec["root_action_aliases"] = len(state["legal_actions"]) - len(
                    set(state["legal_actions"])
                )
                unique_chess_action(state, uci, best)
                nxt = ss[side].call(
                    dict(cmd="chess_apply", move_uci=uci, **chess_payload(state, lane)),
                    remaining(),
                    "referee",
                    "move",
                )
                if result.get("result_fen") and nxt["fen"] != result["result_fen"]:
                    raise RuleMismatch("native search/referee next FEN mismatch")
                state = nxt
            else:
                legal = g.legal_moves()
                rec["referee_legal_count"] = len(legal)
                if best not in legal:
                    raise RuleMismatch(
                        "native selected action rejected by existing referee"
                    )
                g.apply_move(best)
            advance(best, f"ply_{rec['ply']}")
        else:
            out.update(status="CENSORED_HORIZON", terminal=False)
        if out["status"] == "CENSORED_HORIZON":
            terminal = bool(state["terminal"]) if chess else g.is_terminal()
            if terminal:
                v = state["outcome_white"] if chess else g.outcome_for_black()
                out.update(
                    status="COMPLETED" if v is not None else "VOID",
                    terminal=True,
                    candidate_wdl=None
                    if v is None
                    else v * (1 if job["candidate_first"] else -1),
                )
        out["final_state"] = chess_payload(state, lane) if chess else state_payload(g)
        if not chess and isinstance(g, GoGameAdapter):
            out.update(
                referee_history_states=len(g._history_hashes), void=g.is_void_result()
            )
    except TimeoutError as exc:
        out.update(status="CENSORED_TIME", terminal=None, error=str(exc))
    except RuleMismatch as exc:
        out.update(status="RULE_INCOMPATIBLE", terminal=None, error=str(exc))
    except Exception as exc:
        out.update(
            status="PROTOCOL_OR_RUNTIME_FAILURE",
            terminal=None,
            error=repr(exc),
            traceback=traceback.format_exc(),
        )
    finally:
        out["costs"] = {k: s.costs() for k, s in ss.items()}
        out["cost_events"] = {k: s.events for k, s in ss.items()}
        out["physical_nn_rows_including_setup"] = {k: s.rows for k, s in ss.items()}
        for server in ss.values():
            server.close()
    out["seconds"] = time.perf_counter() - start
    out["model_unchanged"] = sha(modelpath) == modelhash
    if not out["model_unchanged"]:
        raise RuntimeError("frozen model changed during benchmark")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--lane", choices=LANES)
    args = ap.parse_args()
    if args.plan:
        print(json.dumps(plan(), sort_keys=True))
        return
    if not (args.validate or args.run):
        ap.error("--validate or --run required after parent freezes plan")
    p = lock_plan()
    if args.validate:
        z = validate_transport(p)
        verify_inputs()
        if not z["passed"]:
            raise SystemExit(2)
        if not args.run:
            return
    path = OUT / "TRANSPORT_VALIDATION.json"
    if not path.exists():
        raise RuntimeError("transport validation required before games")
    validation = read(path)
    if not validation.get("passed") or validation["plan_sha"] != sha(OUT / "PLAN.json"):
        raise RuntimeError("transport validation failed/stale; no games authorized")
    rows = []
    for job in p["jobs"]:
        if args.lane and job["lane"] != args.lane:
            continue
        path = OUT / (job["id"] + ".json")
        if path.exists():
            row = read(path)
            if (
                row["job"] != job
                or row["source"] != BASE
                or row["script_sha"] != sha(__file__)
            ):
                raise RuntimeError("stale stateful result identity")
        else:
            row = play(job)
            write(path, row)
        rows.append(
            dict(
                id=job["id"],
                lane=job["lane"],
                status=row["status"],
                candidate_wdl=row["candidate_wdl"],
                seconds=row["seconds"],
                sha=sha(path),
            )
        )
        print(
            "GENERIC_STATEFUL",
            job["id"],
            row["status"],
            row["candidate_wdl"],
            round(row["seconds"], 3),
            flush=True,
        )
    write(
        OUT / ("SUMMARY_" + (args.lane or "all") + ".json"),
        dict(
            results=rows,
            counts=dict(Counter(r["status"] for r in rows)),
            plan_sha=sha(OUT / "PLAN.json"),
            validation_sha=sha(OUT / "TRANSPORT_VALIDATION.json"),
            limitations=LIMITS,
        ),
    )
    verify_inputs()


if __name__ == "__main__":
    main()
