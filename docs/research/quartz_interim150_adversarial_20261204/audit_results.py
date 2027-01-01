#!/usr/bin/env python3
"""Read-only evidence audit: independent win-four replay; recorded native accounting.
Does not import benchmark drivers, launch engines, fit models, or change source.
"""

from pathlib import Path
from collections import Counter, defaultdict
import datetime, hashlib, json, math, subprocess

DOC = Path(__file__).resolve().parent
ROOT = DOC.parents[2]
OLD = ROOT.parent / "quartz_origin150_direct_decision_20261204"
RUN = ROOT.parent / "quartz_interim150_adversarial_run_20261204"
NATIVE = RUN / "native"
ERRORS = []
OBSERVATIONS = []
HASHED = {}
CHECKS = Counter()


def sha(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    value = h.hexdigest()
    HASHED[str(path)] = value
    return value


def read(path):
    return json.loads(Path(path).read_text())


def check(ok, kind, location, detail=None):
    CHECKS[kind] += 1
    if not ok:
        ERRORS.append(dict(kind=kind, location=str(location), detail=detail))
    return bool(ok)


def canon(moves):
    # Independent colour-preserving D4 action on occupied cells, no imported canonicalizer.
    forms = []
    for reflect in (False, True):
        for rotations in range(4):
            colours = [[], []]
            for ply, action in enumerate(moves):
                row, col = divmod(action, 7)
                if reflect:
                    col = 6 - col
                for _ in range(rotations):
                    row, col = col, 6 - row
                colours[ply % 2].append(7 * row + col)
            forms.append(tuple(tuple(sorted(x)) for x in colours))
    return min(forms)


def wins(board):
    # All four-cell windows, independent from the production last-move ray routine.
    found = set()
    for row in range(7):
        for col in range(7):
            for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
                cells = [(row + k * dr, col + k * dc) for k in range(4)]
                if all(0 <= r < 7 and 0 <= c < 7 for r, c in cells):
                    values = {board[r * 7 + c] for r, c in cells}
                    if len(values) == 1 and 0 not in values:
                        found.update(values)
    return found


def replay(game, opening, loc):
    board = [0] * 49
    for i, action in enumerate(opening["moves"]):
        check(
            type(action) is int and 0 <= action < 49 and board[action] == 0,
            "opening_legal",
            loc,
            action,
        )
        board[action] = 1 if i % 2 == 0 else -1
    check(not wins(board), "opening_nonterminal", loc)
    player = 1 if len(opening["moves"]) % 2 == 0 else -1
    terminal = False
    winner = 0
    for i, move in enumerate(game["moves"]):
        where = f"{loc}/move{i}"
        check(not terminal, "no_moves_after_terminal", where)
        wanted_side = "X" if ((player == 1) == game["x_black"]) else "Y"
        check(move["side"] == wanted_side, "side_colour", where)
        action = move["best"]
        legal = type(action) is int and 0 <= action < 49 and board[action] == 0
        check(legal, "move_legal", where, action)
        check(
            not move.get("illegal") and not move.get("server_restart"),
            "protocol_flags_clear",
            where,
        )
        if not legal:
            return dict(status="invalid", winner=None)
        board[action] = player
        winning = wins(board)
        check(len(winning) <= 1, "single_winner", where)
        if winning:
            winner = next(iter(winning))
            terminal = True
        elif all(board):
            terminal = True
        player = -player
    check(game["plies"] == len(game["moves"]), "plies_count", loc)
    check(terminal, "terminal_reached", loc)
    expected = (1.0 if ((winner == 1) == game["x_black"]) else 0.0) if winner else 0.5
    check(
        game["x_score"] == expected,
        "score_replay",
        loc,
        dict(expected=expected, recorded=game["x_score"]),
    )
    return dict(status="win" if winner else "full_board_draw", winner=winner)


def locked_audit():
    freeze = read(DOC / "FREEZE.json")
    for rel, want in freeze["sources"].items():
        check(sha(OLD / rel) == want, "frozen_source_hash", rel)
    for path, want in freeze["inputs"].items():
        check(sha(path) == want, "frozen_input_hash", path)
    for rel, want in freeze["orchestration_hashes"].items():
        actual = sha(DOC / rel)
        if rel == "common.py" and actual != want:
            git_path = str((DOC / rel).relative_to(ROOT))
            original = subprocess.check_output(
                ["git", "show", "1fc2e31b:" + git_path], cwd=ROOT, text=True
            )
            before = "  h=sha(p);q=objs/h\n  if not q.exists():shutil.copy2(p,q)\n"
            after = "  payload=p.read_bytes();h=hashlib.sha256(payload).hexdigest();q=objs/h\n  if not q.exists():q.write_bytes(payload)\n"
            known_packaging_only = (
                hashlib.sha256(original.encode()).hexdigest() == want
                and original.count(before) == 1
                and original.replace(before, after) == (DOC / rel).read_text()
            )
            check(known_packaging_only, "packaging_revision_exact_diff", rel)
            OBSERVATIONS.append(
                dict(
                    kind="packaging_identity_revision",
                    file=rel,
                    frozen_sha=want,
                    current_sha=actual,
                    exact_expected_diff=known_packaging_only,
                    commits=["1fc2e31b", "78c5b625"],
                    interpretation="Only checkpoint CAS capture changed from hash-then-copy to one byte snapshot. Scientific execution functions unchanged.",
                )
            )
        else:
            check(actual == want, "locked_orchestration_hash", rel)
    check(
        sha(freeze["binary"]) == freeze["binary_sha"], "binary_hash", freeze["binary"]
    )
    old_head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=OLD, text=True
    ).strip()
    old_status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=OLD, text=True
    ).strip()
    check(
        old_head == freeze["source_commit"] and not old_status,
        "source_identity_clean",
        OLD,
    )
    opdoc = read(DOC / "OPENINGS.json")
    openings = {x["opening_id"]: x for x in opdoc["openings"]}
    check(len(openings) == 80, "planned_opening_count", DOC / "OPENINGS.json")
    canonical = {k: canon(v["moves"]) for k, v in openings.items()}
    check(
        len(set(canonical.values())) == len(openings),
        "all_openings_d4_unique",
        DOC / "OPENINGS.json",
    )
    for k, v in openings.items():
        h = hashlib.sha256(json.dumps(canonical[k]).encode()).hexdigest()
        check(h == v["sha"], "opening_canonical_hash", k)
    train_keys = {canonical[k] for k, v in openings.items() if v["split"] == "train"}
    test_keys = {canonical[k] for k, v in openings.items() if v["split"] == "test"}
    check(not (train_keys & test_keys), "train_test_d4_disjoint", "OPENINGS")
    engines = read(
        OLD / "docs/research/quartz_origin150_direct_decision_20261204/ENGINES150.json"
    )
    models = {
        k: v
        for k, v in engines["external"].items()
        if k in ("NN7_41", "NN7_101", "NN7_211", "NN7_X1")
    }
    jobs = read(DOC / "LOCKED_JOBS.json")
    execution = read(DOC / "LOCKED_EXECUTION.json")
    exec_jobs = {x["job"]["id"]: x for x in execution["results"]}
    check(len(jobs) == 30 and len(exec_jobs) == 30, "locked_job_count", "LOCKED")
    strata = []
    totals = Counter()
    manifest_specs = defaultdict(set)
    actual_openings = defaultdict(set)
    for job in jobs:
        jid = job["id"]
        path = RUN / "locked" / (jid + ".jsonl")
        receipt = read(path.with_suffix(".receipt.json"))
        games = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        check(receipt == exec_jobs[jid], "receipt_execution_identity", jid)
        check(receipt["job"] == job, "receipt_job_identity", jid)
        check(receipt["status"] == "COMPLETED", "receipt_status", jid)
        check(receipt["sha"] == sha(path), "locked_raw_hash", jid)
        expected_pairs = Counter(
            (o["opening_id"], c) for o in job["openings"] for c in (False, True)
        )
        observed_pairs = Counter((g["opening_id"], g["x_black"]) for g in games)
        check(expected_pairs == observed_pairs, "colour_pair_completeness", jid)
        check(
            len(games) == receipt["games"] == 2 * len(job["openings"]),
            "job_game_count",
            jid,
        )
        row_totals = {s: Counter() for s in ("X", "Y")}
        counter_differences = Counter()
        iterations = {s: Counter() for s in ("X", "Y")}
        outcome = Counter()
        for i, g in enumerate(games):
            loc = f"{jid}/game{i}"
            o = openings[g["opening_id"]]
            actual_openings[job["phase"]].add(canonical[g["opening_id"]])
            check(
                all(g[k] == job[k] for k in ("model", "x", "y", "phase")),
                "game_job_identity",
                loc,
            )
            check(
                g["job"] == jid and g["split"] == o["split"],
                "game_origin_identity",
                loc,
            )
            check(g["model_sha"] == models[g["model"]]["sha256"], "model_identity", loc)
            for side, spec in (("x", g["x"]), ("y", g["y"])):
                manifest_specs[spec].add(g[side + "_manifest"])
            check(not g["protocol_failure"], "game_protocol_flag", loc)
            rp = replay(g, o, loc)
            outcome[str(g["x_score"])] += 1
            totals["games"] += 1
            totals["moves"] += len(g["moves"])
            totals["independently_replayed_terminal_games"] += int(
                rp["status"] != "invalid"
            )
            for side in ("X", "Y"):
                moves = [m for m in g["moves"] if m["side"] == side]
                agg = g["agg"][side]
                check(agg["moves"] == len(moves), "aggregate_moves", loc + "/" + side)
                for key in ("ec", "rows", "wall_ms", "srv_cpu_ms", "py_cpu_ms"):
                    observed = sum(m[key] or 0 for m in moves)
                    tol = 0 if key in ("ec", "rows") else 0.001001
                    check(
                        abs(observed - agg[key]) <= tol,
                        "aggregate_" + key,
                        loc + "/" + side,
                        dict(sum=observed, recorded=agg[key])
                        if abs(observed - agg[key]) > tol
                        else None,
                    )
                    row_totals[side][key] += agg[key]
                row_totals[side]["moves"] += len(moves)
            for m in g["moves"]:
                spec = g["x"] if m["side"] == "X" else g["y"]
                cap = int(spec.rsplit("@", 1)[1])
                iterations[m["side"]][m["it"]] += 1
                if "_t1@" in spec:
                    check(0 <= m["it"] <= cap, "single_thread_iteration_cap", loc)
                else:
                    check(m["it"] >= 0, "parallel_iterations_nonnegative", loc)
                check(
                    m["rows"] >= 0 and m["nb"] >= 0 and (m["ec"] or 0) >= 0,
                    "physical_counter_nonnegative",
                    loc,
                )
                counter_differences["rows_minus_evaluator_calls"] += m["rows"] - (
                    m["ec"] or 0
                )
                counter_differences["moves_with_rows_ne_ec"] += int(
                    m["rows"] != (m["ec"] or 0)
                )
                totals["physical_nn_rows"] += m["rows"]
                totals["logical_evaluator_calls"] += m["ec"] or 0
        check(
            receipt["protocol_failures"] == sum(g["protocol_failure"] for g in games),
            "protocol_failure_count",
            jid,
        )
        strata.append(
            dict(
                job=jid,
                phase=job["phase"],
                model=job["model"],
                x=job["x"],
                y=job["y"],
                games=len(games),
                paired_openings=len(expected_pairs) // 2,
                unique_d4_openings=len(
                    {canonical[o["opening_id"]] for o in job["openings"]}
                ),
                recorded_x_score_counts=dict(outcome),
                physical_accounting={k: dict(v) for k, v in row_totals.items()},
                iteration_accounting={
                    s: dict(
                        histogram=dict(sorted(h.items())),
                        moves=sum(h.values()),
                        total=sum(it * n for it, n in h.items()),
                        maximum=max(h),
                        nominal_cap=int(
                            job["x" if s == "X" else "y"].rsplit("@", 1)[1]
                        ),
                        nominal_cap_overshoot_moves=sum(
                            n
                            for it, n in h.items()
                            if it > int(job["x" if s == "X" else "y"].rsplit("@", 1)[1])
                        ),
                    )
                    for s, h in iterations.items()
                },
                counter_differences=dict(counter_differences),
            )
        )
    for spec, manifests in manifest_specs.items():
        check(len(manifests) == 1, "same_spec_same_manifest", spec, sorted(manifests))
    for model, row in models.items():
        check(sha(row["path"]) == row["sha256"], "current_nn7_model_hash", model)
    check(
        totals["games"] == execution["planned_games"] == 464,
        "locked_total_games",
        "LOCKED",
    )
    parallel = defaultdict(Counter)
    for st in strata:
        for side, key in (("X", "x"), ("Y", "y")):
            spec = st[key]
            if "_t1@" in spec:
                continue
            v = st["iteration_accounting"][side]
            for field in ("moves", "total", "nominal_cap_overshoot_moves"):
                parallel[spec][field] += v[field]
            parallel[spec]["maximum"] = max(parallel[spec]["maximum"], v["maximum"])
            parallel[spec]["physical_nn_rows"] += st["physical_accounting"][side][
                "rows"
            ]
    OBSERVATIONS.append(
        dict(
            kind="nominal_parallel_budget_overshoot",
            per_arm={k: dict(v) for k, v in parallel.items()},
            interpretation="Parallel @64 is a requested stopping budget, not a strict executed-iteration cap. Observed 65-67 iterations are retained as physical costs, and do not invalidate legal terminal games. Single-thread caps are separately verified.",
        )
    )
    return dict(
        totals=dict(totals),
        strata=strata,
        planned_openings=dict(
            total=len(openings), train_d4=len(train_keys), test_d4=len(test_keys)
        ),
        actual_unique_d4_openings={k: len(v) for k, v in actual_openings.items()},
        manifest_by_spec={k: sorted(v) for k, v in manifest_specs.items()},
        interpretation="Repeated models, caps and references reuse the same 8 test roots. 384 locked games, 16 null games and 64 teacher games are distinct phases, not 464 independent strength observations.",
        source_head=old_head,
        source_clean=not old_status,
    )


def native_audit():
    if not (NATIVE / "ARENA_NATIVE.json").exists():
        return dict(status="pending", reason="Final arena summary absent")
    training = read(NATIVE / "TRAIN_NATIVE.json")
    arena = read(NATIVE / "ARENA_NATIVE.json")
    identity = training["identity"]
    check(arena["identity"] == identity, "native_identity_consistency", "NATIVE")
    for path, want in identity["input_hashes"].items():
        check(sha(path) == want, "native_input_hash", path)
    check(
        sha(identity["plan"]) == identity["plan_sha"],
        "native_plan_hash",
        identity["plan"],
    )
    expected_models = {
        (lane, seed, arm)
        for lane in training["lanes"]
        for seed in (15171, 15181)
        for arm in ("B", "S5", "BA", "EA", "XA")
    }
    fits = {}
    model_alias_groups = defaultdict(list)
    init_groups = defaultdict(set)
    for p in sorted((NATIVE / "models").rglob("*.fit.json")):
        fit = read(p)
        fi = fit["fit_identity"]
        key = (fi["lane"], fi["seed"], fi["arm"])
        check(key not in fits, "unique_fit_receipt", p)
        fits[key] = fit
        check(fi["identity"] == identity, "fit_source_identity", p)
        check(
            fit["steps"] == 48 and fit["selection"] == "none",
            "fit_recipe_steps_selection",
            p,
        )
        adam = fi["arm"] in ("BA", "EA", "XA")
        check(
            fit["optimizer"] == ("Adam" if adam else "SGD")
            and fit["lr"] == (0.01 if adam else 0.08),
            "fit_optimizer_recipe",
            p,
        )
        check(
            [x["epoch"] for x in fit["curve"]] == [0, 8, 16, 24, 32, 40, 48],
            "fit_curve_epochs",
            p,
        )
        check(
            all(
                math.isfinite(v)
                for x in fit["curve"]
                for block in ("fit_root", "weighted")
                for v in x[block].values()
            ),
            "fit_finite_curve",
            p,
        )
        model = p.with_name(fi["arm"] + ".bin")
        h = sha(model)
        check(
            h
            == fit["model_sha"]
            == training["model_hashes"][str(model.relative_to(NATIVE))],
            "fitted_model_hash",
            model,
        )
        check(
            not fit["byte_alias_init"] and h != fi["init_sha"],
            "fit_changed_parameters",
            p,
        )
        init_groups[(fi["lane"], fi["seed"])].add(fi["init_sha"])
        model_alias_groups[h].append(str(model.relative_to(NATIVE)))
    check(
        set(fits) == expected_models and len(fits) == training["actual_fits"] == 230,
        "actual_fit_inventory",
        "NATIVE",
    )
    for key, group in init_groups.items():
        check(len(group) == 1, "same_initialization", key)
    result_map = {
        (x["cli"], x["lane"], x["seed"], x["contrast"]): x for x in arena["results"]
    }
    expected_runs = {
        (cli, lane, seed, pair)
        for cli in ("hetero149", "hetero150")
        for lane in training["lanes"]
        for seed in (15171, 15181)
        for pair in ("S5vsB", "XAvsEA")
    }
    check(
        set(result_map) == expected_runs and len(result_map) == 184,
        "native_invocation_inventory",
        "NATIVE",
    )
    all_outcomes = {False: defaultdict(Counter), True: defaultdict(Counter)}
    native_totals = Counter()
    lane_strata = defaultdict(Counter)
    panel_histories = defaultdict(set)
    for key, summary in sorted(result_map.items()):
        cli, lane, seed, contrast = key
        folder = NATIVE / "arenas" / cli / lane / str(seed) / contrast
        receipt = read(folder / "RUN.json")
        check(receipt == summary, "native_receipt_summary_identity", key)
        check(
            receipt["status"] == "completed" and receipt["returncode"] == 0,
            "native_completed",
            key,
        )
        base_arm, candidate_arm = ("B", "S5") if contrast == "S5vsB" else ("EA", "XA")
        for net, arm in (("B", base_arm), ("Q", candidate_arm)):
            want = fits[(lane, seed, arm)]["model_sha"]
            check(
                sha(folder / "inputs" / (net + ".bin"))
                == receipt["model_hashes"][net]
                == want,
                "arena_model_copy_hash",
                key + (net,),
            )
        alias = receipt["model_hashes"]["B"] == receipt["model_hashes"]["Q"]
        check(receipt["byte_alias"] == alias, "alias_classification", key)
        for stream in ("stdout", "stderr"):
            check(
                sha(NATIVE / receipt[stream]) == receipt[stream + "_sha"],
                "native_stream_hash",
                key + (stream,),
            )
        games = [
            json.loads(line)
            for line in (NATIVE / receipt["stdout"]).read_text().splitlines()
            if line.strip()
        ]
        expected_families = (
            (1494000, 1494001) if cli == "hetero149" else (1504000, 1504001)
        )
        check(
            len(games) == 4
            and Counter((g["family"], g["swap"]) for g in games)
            == Counter((f, s) for f in expected_families for s in (False, True)),
            "native_panel_pair_completeness",
            key,
        )
        outcome = Counter(win=0, loss=0, draw=0, censored=0)
        costs = {"B": Counter(), "Q": Counter()}
        for gi, g in enumerate(games):
            loc = key + (gi,)
            n0 = g["initial_plies"]
            check(
                g["lane"] == lane and g["split"] == "arena" and g["type"] == "game",
                "native_game_identity",
                loc,
            )
            check(
                len(g["history"]) == n0 + len(g["moves"]), "native_history_length", loc
            )
            check(len(g["moves"]) <= 96, "native_move_cap", loc)
            panel_histories[(cli, lane, g["family"])].add(
                tuple(g["history_debug"][:n0])
            )
            check(
                (g["candidate_wdl"] in (-1, 0, 1))
                if g["terminal"]
                else g["candidate_wdl"] is None,
                "native_censor_semantics",
                loc,
            )
            label = (
                {-1: "loss", 0: "draw", 1: "win"}[g["candidate_wdl"]]
                if g["terminal"]
                else "censored"
            )
            outcome[label] += 1
            native_totals["games"] += 1
            native_totals["alias_games" if alias else "nonalias_games"] += 1
            lane_strata[(cli, lane, contrast, "alias" if alias else "nonalias")][
                label
            ] += 1
            for j, m in enumerate(g["moves"]):
                q = m["receipt"]
                net = m["network"]
                check(
                    net in ("B", "Q")
                    and ((net == "Q") == (m["player"] == g["candidate_player"])),
                    "native_network_player",
                    loc + (j,),
                )
                check(
                    q["arm"] == "B" and q["cap"] == 16,
                    "native_frozen_search",
                    loc + (j,),
                )
                check(
                    q["best"] == g["history"][n0 + j]
                    and q["best"] in q["legal"]
                    and q["best_debug"] in q["legal_debug"],
                    "native_action_receipt",
                    loc + (j,),
                )
                check(
                    0 <= q["evals"] <= q["visits"] + 1 and 0 <= q["visits"] <= 16,
                    "native_evaluator_visit_cap",
                    loc + (j,),
                )
                c = costs[net]
                c["moves"] += 1
                for field in (
                    "evals",
                    "visits",
                    "wall_ns",
                    "thread_cpu_ns",
                    "child_cpu_ns",
                    "audit_cpu_ns",
                    "audit_wall_ns",
                    "export_cpu_ns",
                    "export_wall_ns",
                ):
                    c[field] += q[field]
                c["proof_nodes"] += sum(
                    q[k]["nodes"] for k in ("guard", "observed", "paid")
                )
                native_totals["moves"] += 1
                native_totals["physical_native_mlp_evaluations"] += q["evals"]
        check(dict(outcome) == receipt["outcomes"], "native_outcome_accounting", key)
        check(
            {k: dict(v) for k, v in costs.items()} == receipt["costs"],
            "native_cost_accounting",
            key,
        )
        all_outcomes[alias][contrast].update(outcome)
    check(
        native_totals["games"] == arena["completed_games"] == 736,
        "native_game_inventory",
        "NATIVE",
    )
    for flag, field in ((False, "nonalias_outcomes"), (True, "alias_outcomes")):
        check(
            {k: dict(v) for k, v in all_outcomes[flag].items()} == arena[field],
            "native_alias_summary",
            field,
        )
    for key, histories in panel_histories.items():
        check(len(histories) == 1, "native_same_compiled_root_across_seed_pair", key)
    return dict(
        status="complete",
        totals=dict(native_totals),
        actual_fits=len(fits),
        invocations=len(result_map),
        distinct_model_byte_hashes=len(model_alias_groups),
        model_alias_groups=[
            dict(sha=h, paths=v)
            for h, v in sorted(model_alias_groups.items())
            if len(v) > 1
        ],
        panel_identities=len(panel_histories),
        strata=[
            dict(
                cli=k[0],
                lane=k[1],
                contrast=k[2],
                model_identity=k[3],
                outcomes=dict(v),
            )
            for k, v in sorted(lane_strata.items())
        ],
        interpretation="Native analysis verifies receipts/history/counters and frozen model bytes. It is not an independent 23-engine rules replay. 92 lane/CLI/family labels are repeated across optimizer seeds and contrasts; aliases are not independent algorithms.",
    )


def main():
    result = dict(
        schema="interim150_evidence_audit_v1",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        audit_scope="Evidence-only: independent locked win-four replay plus native training/hash/schema/accounting audit; no engine execution or fitting.",
        script_sha=sha(__file__),
    )
    for name, func in (("locked", locked_audit), ("native", native_audit)):
        try:
            result[name] = func()
        except Exception as exc:
            ERRORS.append(dict(kind="audit_exception", location=name, detail=repr(exc)))
            result[name] = dict(status="incomplete")
    result["checks"] = dict(CHECKS)
    result["errors"] = ERRORS
    result["observations"] = OBSERVATIONS
    result["error_count"] = len(ERRORS)
    result["input_hashes"] = HASHED
    result["status"] = (
        "VERIFIED_WITH_STATED_SCOPE" if not ERRORS else "DEFECTS_OR_INCOMPLETE"
    )
    path = RUN / "AUDIT_LOCKED.json"
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            dict(
                status=result["status"],
                errors=ERRORS[:20],
                error_count=len(ERRORS),
                locked=result["locked"].get("totals"),
                native=result["native"].get("totals"),
                report=str(path),
                report_sha=sha(path),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
