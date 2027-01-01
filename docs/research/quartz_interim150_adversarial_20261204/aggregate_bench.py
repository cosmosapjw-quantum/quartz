#!/usr/bin/env python3
"""Aggregate only completed interim150 evidence; never run engines or fit models."""

from pathlib import Path
from collections import Counter, defaultdict
import csv, datetime, hashlib, json, math, subprocess

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
OLD = ROOT.parent / "quartz_origin150_direct_decision_20261204"
RUN = ROOT.parent / "quartz_interim150_adversarial_run_20261204"
BASE = "7730cae3b7e15756ede88cab3986d4306997f013"
PRIOR_PUBLICATION = "55301f08b952b8bd28dda6d56f5a5b76de3e1bf2"
PRIOR_RESULTS_SHA = "fa7f13b904929ac03b02fdb9dae5ac7619ecfa64b63d021c5d8709a6df8c29d3"
EXPECTED = dict(
    locked=384,
    null=16,
    teacher=64,
    native=736,
    nn7=192,
    generic_stateless=144,
    generic_stateful=144,
    external_stateful=80,
    openspiel=8,
)
HASHES = {}
RECORDS = []
CHECKS = Counter()
FAMILIES = ["TTT", "Gomoku", "Chess", "Go", "C4", "Hex"]


def sha_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def payload(path, want=None):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError("Required completed artifact absent: " + str(path))
    blob = path.read_bytes()
    h = sha_bytes(blob)
    if want is not None and want != h:
        raise RuntimeError("Hash mismatch: " + str(path))
    HASHES[str(path)] = h
    return blob


def read(path, want=None):
    return json.loads(payload(path, want))


def lines(path, want=None):
    return [
        json.loads(x) for x in payload(path, want).decode().splitlines() if x.strip()
    ]


def require(ok, label):
    CHECKS[label] += 1
    if not ok:
        raise RuntimeError("Evidence consistency failure: " + label)


def family(lane):
    if lane == "tictactoe":
        return "TTT"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "Gomoku"
    if lane.startswith("chess"):
        return "Chess"
    if lane.startswith("go"):
        return "Go"
    return {"gravity_connect4": "C4", "hex5": "Hex"}[lane]


def ratio(a, b):
    return a / b if a is not None and b not in (None, 0) else None


def points_from_wdl(wdl):
    require(wdl in (-1, 0, 1), "wdl_domain")
    return (wdl + 1) / 2


def reference(path, index=None):
    path = Path(path)
    z = dict(path=str(path), sha256=HASHES[str(path)])
    if index is not None:
        z["jsonl_record_index"] = index
    return z


def add(phase, game_id, lane, cluster, status, score, terminal, raw, **kwargs):
    if score is not None:
        require(score in (0, 0.5, 1), "score_domain")
        outcome = {0: "loss", 0.5: "draw", 1: "win"}[score]
    elif status.startswith("CENSORED"):
        outcome = "censored"
    elif status == "SCORE_DISAGREEMENT":
        outcome = "score_disagreement"
    elif status in ("RULE_INCOMPATIBLE", "PROTOCOL_FAILURE"):
        outcome = "protocol_failure"
    else:
        outcome = "execution_failure"
    row = dict(
        phase=phase,
        game_id=game_id,
        lane=lane,
        family=family(lane),
        cluster=cluster,
        status=status,
        score=score,
        outcome=outcome,
        recorded_terminal=bool(terminal),
        raw=raw,
        alias=False,
    )
    row.update(kwargs)
    RECORDS.append(row)
    return row


def p2_cost(game):
    result = {}
    for side, a in game["agg"].items():
        result[side] = dict(
            moves=a["moves"],
            rows=a["rows"],
            decision_rows=a["rows"],
            cpu_ms=a["py_cpu_ms"] + a["srv_cpu_ms"],
            wall_ms=a["wall_ms"],
            evaluator_calls=a["ec"],
        )
    return result


def summaries(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r.get(k) for k in keys)].append(r)
    return [
        dict(zip(keys, key), **scorecard(group))
        for key, group in sorted(groups.items(), key=lambda x: str(x[0]))
    ]


def scorecard(rows):
    c = Counter(r["outcome"] for r in rows)
    statuses = Counter(r["status"] for r in rows)
    n = len(rows)
    scored = c["win"] + c["draw"] + c["loss"]
    pts = c["win"] + 0.5 * c["draw"]
    unknown = n - scored
    costs = defaultdict(Counter)
    coverage = Counter()
    cluster_rows = defaultdict(list)
    for r in rows:
        cluster_rows[r["cluster"]].append(r)
        for side, record in r.get("costs", {}).items():
            coverage[side] += 1
            costs[side].update(record)
    normalized = {}
    for side, a in costs.items():
        v = dict(a)
        for source, target in (
            ("rows", "rows_per_move"),
            ("decision_rows", "decision_rows_per_move"),
            ("transport_rows", "transport_rows_per_move"),
            ("cpu_ms", "cpu_ms_per_move"),
            ("decision_cpu_ms", "decision_cpu_ms_per_move"),
            ("wall_ms", "wall_ms_per_move"),
        ):
            if source in a:
                v[target] = ratio(a[source], a.get("moves"))
        v["games_with_costs"] = coverage[side]
        normalized[side] = v
    side_x = normalized.get("X", normalized.get("Q", {}))
    side_y = normalized.get("Y", normalized.get("B", {}))
    ratios = {
        k: ratio(side_x.get(k), side_y.get(k))
        for k in (
            "rows_per_move",
            "decision_rows_per_move",
            "cpu_ms_per_move",
            "decision_cpu_ms_per_move",
            "wall_ms_per_move",
        )
    }
    clusters = []
    for k, rr in sorted(cluster_rows.items()):
        known = [r["score"] for r in rr if r["score"] is not None]
        clusters.append(
            dict(
                id=k,
                games=len(rr),
                scored=len(known),
                score=sum(known) / len(known) if known else None,
                colours=sorted(
                    {
                        str(r.get("candidate_colour"))
                        for r in rr
                        if r.get("candidate_colour") is not None
                    }
                ),
            )
        )
    return dict(
        planned=n,
        executed=n,
        win=c["win"],
        draw=c["draw"],
        loss=c["loss"],
        censored=c["censored"],
        protocol_failure=c["protocol_failure"],
        execution_failure=c["execution_failure"],
        score_disagreement=c["score_disagreement"],
        scored=scored,
        unknown=unknown,
        recorded_terminal=sum(r["recorded_terminal"] for r in rows),
        completed_score=pts / scored if scored else None,
        fixed_N_outcome_bounds=[pts / n, (pts + unknown) / n] if n else None,
        alias_games=sum(r["alias"] for r in rows),
        statuses=dict(statuses),
        configuration_count=len({r["lane"] for r in rows}),
        opening_cluster_count=len(cluster_rows),
        clusters=clusters,
        costs=normalized,
        candidate_to_reference_per_move_ratios=ratios,
    )


def lock_checks():
    f = read(D / "FREEZE.json")
    for path, h in f["sources"].items():
        payload(OLD / path, h)
    for path, h in f["inputs"].items():
        payload(path, h)
    payload(f["binary"], f["binary_sha"])
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=OLD, text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=OLD, text=True
    ).strip()
    require(head == BASE and not status, "original_source_unchanged")
    rel = "docs/research/quartz_origin150_direct_decision_20261204/MATHHARNESS150.json"
    return dict(
        source_commit=head,
        source_clean=True,
        mathharness_path=str(OLD / rel),
        mathharness_sha=f["sources"][rel],
        mathharness_weights_updated=False,
        binary_sha=f["binary_sha"],
    )


def aggregate_locked():
    manifest = read(D / "LOCKED_EXECUTION.json")
    jobs = read(D / "LOCKED_JOBS.json")
    require(len(manifest["results"]) == len(jobs) == 30, "locked_30_jobs")
    jobmap = {x["id"]: x for x in jobs}
    for receipt in manifest["results"]:
        job = receipt["job"]
        jid = job["id"]
        require(
            jobmap[jid] == job and receipt["status"] == "COMPLETED",
            "locked_job_completed",
        )
        path = RUN / receipt["raw"]
        games = lines(path, receipt["sha"])
        require(
            len(games) == receipt["games"] == 2 * len(job["openings"]),
            "locked_expected_games",
        )
        require(
            Counter((g["opening_id"], g["x_black"]) for g in games)
            == Counter(
                (o["opening_id"], c) for o in job["openings"] for c in (False, True)
            ),
            "locked_colour_pairs",
        )
        for i, g in enumerate(games):
            require(
                g["x"] == job["x"]
                and g["y"] == job["y"]
                and g["model"] == job["model"],
                "locked_comparator_identity",
            )
            status = "PROTOCOL_FAILURE" if g["protocol_failure"] else "COMPLETED"
            add(
                job["phase"],
                jid + "/" + str(i),
                "gomoku7",
                g["opening_id"],
                status,
                None if g["protocol_failure"] else g["x_score"],
                not g["protocol_failure"],
                reference(path, i),
                job=jid,
                model=g["model"],
                model_sha=g["model_sha"],
                x=g["x"],
                y=g["y"],
                candidate_colour="black" if g["x_black"] else "white",
                costs=p2_cost(g),
            )
    audit = read(RUN / "AUDIT_LOCKED.json")
    require(
        audit["error_count"] == 0 and audit["locked"]["totals"]["games"] == 464,
        "locked_independent_replay_audit",
    )
    return dict(
        by_job=summaries(
            [r for r in RECORDS if r["phase"] in ("locked", "null", "teacher")],
            ["phase", "job", "model", "x", "y"],
        ),
        audit_reference=reference(RUN / "AUDIT_LOCKED.json"),
        qualifications=audit["observations"],
        scope="Eight D4 test roots reused across four evaluators and six configurations; null and teacher phases separate. Costs are measured physical NN rows and Python plus server CPU per move. Shared-host time is descriptive.",
    )


def aggregate_native():
    tr = read(RUN / "native/TRAIN_NATIVE.json")
    ar = read(RUN / "native/ARENA_NATIVE.json")
    require(
        tr["actual_fits"] == 230 and len(tr["model_hashes"]) == 230,
        "native_230_actual_fits",
    )
    require(
        ar["invocation_count"] == 184 and ar["completed_games"] == 736,
        "native_completed_plan",
    )
    require(tr["identity"] == ar["identity"], "native_identity")
    for path, h in tr["model_hashes"].items():
        payload(RUN / "native" / path, h)
    for receipt in ar["results"]:
        require(
            receipt["status"] == "completed" and receipt["returncode"] == 0,
            "native_invocation_completed",
        )
        path = RUN / "native" / receipt["stdout"]
        games = lines(path, receipt["stdout_sha"])
        require(len(games) == 4, "native_four_game_invocation")
        alias = receipt["model_hashes"]["B"] == receipt["model_hashes"]["Q"]
        require(alias == receipt["byte_alias"], "native_byte_alias")
        for i, g in enumerate(games):
            terminal = g["terminal"]
            wdl = g["candidate_wdl"]
            require(
                (wdl in (-1, 0, 1)) if terminal else wdl is None,
                "native_censor_not_draw",
            )
            cost = {"B": Counter(), "Q": Counter()}
            for m in g["moves"]:
                q = m["receipt"]
                a = cost[m["network"]]
                a["moves"] += 1
                a["rows"] += q["evals"]
                a["decision_rows"] += q["evals"]
                a["evaluator_calls"] += q["evals"]
                a["visits"] += q["visits"]
                a["wall_ms"] += q["wall_ns"] / 1e6
                a["search_thread_cpu_ms"] += q["thread_cpu_ns"] / 1e6
                a["child_cpu_ms"] += q["child_cpu_ns"] / 1e6
            game_id = "/".join(
                map(
                    str,
                    (
                        receipt["cli"],
                        g["lane"],
                        receipt["seed"],
                        receipt["contrast"],
                        g["family"],
                        g["swap"],
                    ),
                )
            )
            add(
                "native",
                game_id,
                g["lane"],
                f"{receipt['cli']}/{g['lane']}/{g['family']}",
                "COMPLETED" if terminal else "CENSORED_HORIZON",
                points_from_wdl(wdl) if terminal else None,
                terminal,
                reference(path, i),
                alias=alias,
                contrast=receipt["contrast"],
                cli=receipt["cli"],
                seed=receipt["seed"],
                candidate_colour=g["candidate_player"],
                models=receipt["model_hashes"],
                x=receipt["candidate_arm"],
                y=receipt["base_arm"],
                costs={k: dict(v) for k, v in cost.items()},
            )
    rows = [r for r in RECORDS if r["phase"] == "native"]
    audit = read(RUN / "AUDIT_LOCKED.json")
    return dict(
        actual_fits=230,
        distinct_parameter_hashes=len(set(tr["model_hashes"].values())),
        fits_source=reference(RUN / "native/TRAIN_NATIVE.json"),
        contract=tr["contract"],
        by_lane=summaries(rows, ["contrast", "lane", "alias"]),
        by_lane_cli=summaries(rows, ["contrast", "lane", "cli", "alias"]),
        by_family=summaries(rows, ["contrast", "family", "alias"]),
        by_contrast=summaries(rows, ["contrast", "alias"]),
        byte_alias_groups=audit["native"]["model_alias_groups"],
        scope="Actual fresh optimizer fits on frozen historical data. Native B search on both sides, cap16. Fixed compiled replay panels; same lane/CLI/family is reused across two seeds and contrasts. Identical bytes are separated from algorithm contrasts. No full 23-rule independent replay claim.",
    )


def nn7_category(job):
    jid = job["id"]
    if jid.startswith("same_"):
        teacher = job["xm"].rsplit("_", 1)[0]
        ref = job["y"].split("_", 1)[0]
        return f"same_{teacher}_trained_vs_{ref}"
    return jid.split("_", 1)[0]


def aggregate_nn7():
    manifest = read(D / "NN7_EXECUTION.json")
    fits = read(D / "NN7_FITS.json")
    require(
        len(fits["fits"]) == manifest["fits"] == 4 and manifest["planned_games"] == 192,
        "nn7_complete_plan",
    )
    for fit in fits["fits"]:
        require(fit["exit"] == 0, "nn7_optimizer_completed")
        payload(fit["model"], fit["model_sha"])
        payload(RUN / fit["log"], fit["log_sha"])
    for receipt in manifest["results"]:
        require(receipt["status"] == "COMPLETED", "nn7_job_completed")
        job = receipt["job"]
        path = RUN / receipt["raw"]
        games = lines(path, receipt["sha"])
        require(len(games) == receipt["games"] == 16, "nn7_game_count")
        require(
            Counter((g["opening_id"], g["x_black"]) for g in games)
            == Counter(
                (o["opening_id"], c) for o in job["openings"] for c in (False, True)
            ),
            "nn7_eight_paired_clusters",
        )
        for i, g in enumerate(games):
            require(
                all(g[k] == job[k] for k in ("x", "y", "xm", "ym")),
                "nn7_models_comparators",
            )
            fail = g["protocol_failure"]
            add(
                "nn7",
                job["id"] + "/" + str(i),
                "gomoku7",
                g["opening_id"],
                "PROTOCOL_FAILURE" if fail else "COMPLETED",
                None if fail else g["x_score"],
                not fail,
                reference(path, i),
                job=job["id"],
                comparison=nn7_category(job),
                seed=int(job["xm"].rsplit("_", 1)[1]),
                x=g["x"],
                y=g["y"],
                xm=g["xm"],
                ym=g["ym"],
                model_hashes={
                    side: g["model_hashes"][g[key]]["sha"]
                    for side, key in (("X", "xm"), ("Y", "ym"))
                },
                candidate_colour="black" if g["x_black"] else "white",
                costs=p2_cost(g),
            )
    rows = [r for r in RECORDS if r["phase"] == "nn7"]
    analysis = read(D / "NN7_ANALYSIS.json")
    require(
        analysis["total_games"] == 192 and analysis["unique_post_openings"] == 8,
        "nn7_independent_analysis_inventory",
    )
    grouped = summaries(rows, ["comparison"])
    for card in grouped:
        earlier = analysis["aggregate"][card["comparison"]]
        require(
            (card["win"], card["draw"], card["loss"])
            == (earlier["W"], earlier["D"], earlier["L"]),
            "nn7_independent_score_consistency",
        )
        require(card["opening_cluster_count"] == 8, "nn7_no_pseudoreplication")
        card["existing_conditional_cluster_bootstrap"] = dict(
            score95=earlier["percentile95_cluster_score"],
            rows_per_move_ratio95=earlier["percentile95_cluster_cost_ratio"],
            scope=earlier["scope"],
            degenerate=earlier["conditional_cluster_interval_degenerate"],
        )
        card["existing_crossed_opening_seed_bootstrap"] = earlier[
            "crossed_opening_seed_bootstrap"
        ]
    return dict(
        actual_fits=4,
        by_job=summaries(rows, ["comparison", "job", "seed", "x", "y", "xm", "ym"]),
        by_comparison=grouped,
        training=fits,
        independent_analysis_reference=reference(D / "NN7_ANALYSIS.json"),
        training_and_teacher_limitations=analysis["limitations"],
        teacher_comparison=analysis["teacher_comparison"],
        scope="Keep search-only same-evaluator contrasts distinct from learned-checkpoint contrasts under identical A1 search; combined condition is secondary. Eight shared opening clusters, two optimizer seeds; never 192 iid trials.",
    )


def generic_cost(game, stateful):
    result = {}
    for side in ("X", "Y"):
        ms = [m for m in game.get("moves", []) if m["side"] == side]
        z = dict(moves=len(ms))
        if stateful and side in game.get("costs", {}):
            a = game["costs"][side]
            total = a["total"]
            search = a["search"]
            transport = a["transport"]
            require(
                a["physical_rows_accounted"], "stateful_all_physical_rows_accounted"
            )
            z.update(
                rows=total["physical_nn_rows"],
                decision_rows=search["physical_nn_rows"],
                transport_rows=transport["physical_nn_rows"],
                cpu_ms=1000
                * (total["python_cpu_seconds"] + total["server_cpu_seconds"]),
                decision_cpu_ms=1000
                * (search["python_cpu_seconds"] + search["server_cpu_seconds"]),
                wall_ms=1000 * total["wall_seconds"],
            )
        else:
            z.update(
                rows=game.get("physical_nn_rows_including_setup", {}).get(side, 0),
                decision_rows=sum(m["cost"]["physical_nn_rows"] for m in ms),
                decision_cpu_ms=1000
                * sum(
                    m["cost"]["python_cpu_seconds"] + m["cost"]["server_cpu_seconds"]
                    for m in ms
                ),
            )
        result[side] = z
    return result


def aggregate_generic(folder, stateful):
    phase = "generic_stateful" if stateful else "generic_stateless"
    plan = read(RUN / folder / "PLAN.json")
    require(plan["games"] == len(plan["jobs"]) == 144, "generic_full_plan")
    bylane = defaultdict(list)
    for j in plan["jobs"]:
        bylane[j["lane"]].append(j)
    require(len(bylane) == 18, "generic_18_configurations")
    for lane, jobs in sorted(bylane.items()):
        summary_path = RUN / folder / ("SUMMARY_" + lane + ".json")
        summary = read(summary_path)
        require(
            summary["plan_sha"] == HASHES[str(RUN / folder / "PLAN.json")],
            "generic_summary_plan_hash",
        )
        manifest = {r["id"]: r for r in summary["results"]}
        require(set(manifest) == {j["id"] for j in jobs}, "generic_complete_lane")
        for job in jobs:
            info = manifest[job["id"]]
            path = RUN / folder / (job["id"] + ".json")
            g = read(path, info["sha"])
            require(
                g["job"] == job and g["status"] == info["status"],
                "generic_game_manifest_identity",
            )
            require(
                g["source"] == BASE and g["model_unchanged"],
                "generic_frozen_model_source",
            )
            payload(g["model"], g["model_sha"])
            status = g["status"]
            terminal = g.get("terminal", False)
            score = (
                points_from_wdl(g["candidate_wdl"])
                if status == "COMPLETED" and terminal
                else None
            )
            if stateful:
                require(
                    g["candidate_scope"] == "generic_meta23_subset",
                    "stateful_not_full_C3LI",
                )
                require(
                    all(x["root_native_features_equal"] for x in g.get("syncs", [])),
                    "stateful_synchronized_root_features",
                )
            add(
                phase,
                job["id"],
                lane,
                lane + "/" + str(job["opening_seed"]),
                status,
                score,
                terminal,
                reference(path),
                cap=job["cap"],
                pair=job["pair"],
                candidate_colour="first" if job["candidate_first"] else "second",
                candidate_scope=g["candidate_scope"],
                x="candidate_transfer",
                y="baseline",
                model_sha=g["model_sha"],
                costs=generic_cost(g, stateful),
            )
    rows = [r for r in RECORDS if r["phase"] == phase]
    result = dict(
        by_lane_cap=summaries(rows, ["lane", "cap", "candidate_scope"]),
        by_family_cap=summaries(rows, ["family", "cap", "candidate_scope"]),
        by_family=summaries(rows, ["family", "candidate_scope"]),
        limitations=summary["limitations"],
        interpretation="Primary cross-game transfer with native history-preserving transport; generic meta23 subset for every lane."
        if stateful
        else "Diagnostic only: stateless transport loses native-history feature information. Retained as executed evidence, excluded from primary transfer claims.",
    )
    if stateful:
        val = read(RUN / folder / "TRANSPORT_VALIDATION.json")
        require(
            val["passed"] and val["all_byte_identical"] and len(val["rows"]) == 34,
            "stateful_archived_transport_gate",
        )
        require(
            val["plan_sha"] == HASHES[str(RUN / folder / "PLAN.json")],
            "stateful_transport_plan_identity",
        )
        result["unscored_transport_validation"] = dict(
            reference=reference(RUN / folder / "TRANSPORT_VALIDATION.json"),
            rows=34,
            configurations=17,
            both_arms=True,
            all_byte_identical=True,
            scope=val["note"],
        )
    return result


def aggregate_external():
    audit = read(D / "EXTERNAL_AUDIT.json")
    plan = read(RUN / "external_stateful/PLAN.json")
    summary = read(RUN / "external_stateful/SUMMARY.json")
    require(
        summary["completed"] == summary["planned"] == len(summary["results"]) == 80,
        "external_80_receipts",
    )
    require(
        summary["plan_sha"] == HASHES[str(RUN / "external_stateful/PLAN.json")],
        "external_plan_identity",
    )
    require(
        len(audit["receipts"]) == 80
        and audit["totals"]["all80_physical_row_accounting_identities_pass"],
        "external_independent_audit_complete",
    )
    byid = {x["cell"]["id"]: x for x in summary["results"]}
    require(
        set(byid)
        == {c["id"] for c in plan["cells"]}
        == {x["cell_id"] for x in audit["receipts"]},
        "external_cell_inventory",
    )
    for a in audit["receipts"]:
        path = Path(a["source_path"])
        g = read(path, a["source_sha256"])
        cell = g["cell"]
        require(g == byid[a["cell_id"]], "external_raw_summary_identity")
        require(
            cell["id"] == a["cell_id"]
            and cell["arm"] == a["arm"]
            and cell["lane"] == a["lane"],
            "external_audit_cell_identity",
        )
        status = a["adjusted_status"]
        wdl = a["adjusted_native_side_wdl"]
        score = points_from_wdl(wdl) if status == "TERMINAL" else None
        p = a["physical_nn_rows"]
        own_moves = sum(bool(m.get("own")) for m in g["moves"])
        add(
            "external_stateful",
            a["cell_id"],
            a["lane"],
            a["lane"] + "/opening" + str(a["opening"]),
            status,
            score,
            a["raw_status"] == "TERMINAL",
            reference(path),
            arm=a["arm"],
            engine=a["external_engine"],
            x=a["arm"],
            y=a["external_engine"],
            candidate_colour=a["native_colour"],
            raw_status=a["raw_status"],
            raw_native_wdl=a["raw_project_native_side_wdl"],
            costs={
                "X": dict(
                    moves=own_moves,
                    rows=p["total"],
                    decision_rows=p["decision_search"],
                    transport_rows=p["transport"],
                )
            },
        )
    rows = [r for r in RECORDS if r["phase"] == "external_stateful"]
    require(
        dict(Counter(r["status"] for r in rows))
        == audit["totals"]["adjusted_statuses"],
        "external_adjusted_statuses",
    )
    return dict(
        by_lane_arm=summaries(rows, ["lane", "arm", "engine"]),
        by_engine_arm=summaries(rows, ["engine", "arm"]),
        by_family_arm=summaries(rows, ["family", "arm"]),
        by_arm=summaries(rows, ["arm"]),
        audit_reference=reference(D / "EXTERNAL_AUDIT.json"),
        audited_totals=audit["totals"],
        blocked=plan["blocked"],
        budgets=plan["budgets"],
        failures=audit["failures"],
        field_semantics=audit["field_semantics"],
        limitations=audit["limitations"],
        scope="Project native MCTS versus actual external engines. Two Go score-disagreement cells remain unscored; one Rapfi runtime abort remains failure, not loss. External engines are not cost-matched to native MCTS. Same opponent/opening/colour controls compare native baseline and generic candidate transfer.",
    )


def aggregate_openspiel():
    audit = read(
        D / "OPENSPIEL_ANALYSIS.json",
        "4a688a88d401a7cbb7314bb73fcac2ab7fa1b12ae75510568f06baabb633a608",
    )
    plan = read(D / "OPENSPIEL_PLAN.json")
    summary = read(RUN / "openspiel/SUMMARY.json")
    require(
        plan["games"] == summary["planned_games"] == summary["result_receipts"] == 8,
        "openspiel_complete_eight_cell_plan",
    )
    require(
        summary["plan_sha"] == HASHES[str(D / "OPENSPIEL_PLAN.json")],
        "openspiel_plan_hash",
    )
    require(audit["frozen_source_commit"] == BASE, "openspiel_frozen_source")
    require(
        audit["totals"]["result_receipts"] == 8
        and audit["totals"]["referee_terminal_verified"] == 8
        and audit["totals"]["native_terminal_certified"] == 0,
        "openspiel_adjudication_scope",
    )
    for path, h in plan["locks"].items():
        payload(path, h)
    raw_map = {x["id"]: x for x in summary["receipts"]}
    cells = {x["id"]: x for x in plan["cells"]}
    require(
        set(raw_map) == set(cells) == {a["cell_id"] for a in audit["receipts"]},
        "openspiel_cell_identity",
    )
    for a in audit["receipts"]:
        path = Path(a["source_path"])
        g = read(path, a["source_sha256"])
        cell = cells[a["cell_id"]]
        require(
            g["cell"] == cell and raw_map[a["cell_id"]]["sha256"] == a["source_sha256"],
            "openspiel_raw_audit_identity",
        )
        require(
            g["plan_sha"] == a["plan_sha256"] == summary["plan_sha"],
            "openspiel_cell_plan_hash",
        )
        require(
            g["source_commit"] == BASE
            and g["model_unchanged"]
            and g["model_sha"] == a["model_sha256"] == plan["model"]["sha256"],
            "openspiel_model_source_identity",
        )
        require(
            g["status"] == a["raw_status"] == "RULE_INCOMPATIBLE"
            and g["native_side_wdl"] is None,
            "openspiel_preserved_raw_failures",
        )
        require(
            a["adjudicated_status"] == "TERMINAL_REFEREE_ADJUDICATED"
            and a["referee_terminal_verified"]
            and a["all_recorded_actions_legal"],
            "openspiel_saved_referee_adjudication",
        )
        require(
            a["native_terminal_status"] == "unresolved_no_explicit_receipt"
            and not a["native_final_response_body_saved"],
            "openspiel_native_terminal_not_certified",
        )
        require(
            a["native_costs"] == g["native_costs"]
            and a["native_costs"]["physical_rows_accounted"],
            "openspiel_physical_costs",
        )
        cost = a["native_costs"]
        total = cost["total"]
        search = cost["search"]
        transport = cost["transport"]
        native_moves = sum(bool(m["native"]) for m in g["moves"])
        add(
            "openspiel",
            a["cell_id"],
            "tictactoe",
            "tictactoe/" + str(cell["opening_seed"]),
            a["adjudicated_status"],
            points_from_wdl(a["adjudicated_native_side_wdl"]),
            False,
            reference(path),
            arm=a["arm"],
            engine="OpenSpiel exhaustive minimax",
            x=a["arm"],
            y="OpenSpiel exhaustive minimax",
            cap=16,
            candidate_colour=a["native_colour"],
            raw_status=a["raw_status"],
            raw_native_wdl=None,
            referee_terminal_verified=True,
            native_terminal_status=a["native_terminal_status"],
            native_final_response_body_saved=False,
            postgame_protocol_assertion_failure=a["postgame_assertion_failure"],
            score_basis="Saved complete legal history and matching OpenSpiel/local-adapter terminal returns; not native-terminal certified",
            opening_minimax_native_value=a["opening_minimax_native_value"],
            episode_regret_wdl_units=a["episode_regret_wdl_units"],
            costs={
                "X": dict(
                    moves=native_moves,
                    rows=total["physical_nn_rows"],
                    decision_rows=search["physical_nn_rows"],
                    transport_rows=transport["physical_nn_rows"],
                    cpu_ms=1000
                    * (total["python_cpu_seconds"] + total["server_cpu_seconds"]),
                    decision_cpu_ms=1000
                    * (search["python_cpu_seconds"] + search["server_cpu_seconds"]),
                    wall_ms=1000 * total["wall_seconds"],
                )
            },
        )
    rows = [r for r in RECORDS if r["phase"] == "openspiel"]
    require(
        Counter((r["arm"], r["cluster"], r["candidate_colour"]) for r in rows)
        == Counter(
            (
                cell["arm"],
                "tictactoe/" + str(cell["opening_seed"]),
                "X/player0" if cell["native_first"] else "O/player1",
            )
            for cell in plan["cells"]
        ),
        "openspiel_paired_colour_opening_blocks",
    )
    cards = summaries(rows, ["arm"])
    for c in cards:
        a = audit["by_arm"][c["arm"]]
        require(
            (c["win"], c["draw"], c["loss"])
            == (a["wdl"]["wins"], a["wdl"]["draws"], a["wdl"]["losses"]),
            "openspiel_adjudicated_wdl_accounting",
        )
        c["raw_statuses"] = a["raw_statuses"]
        c["winning_opportunities"] = a["winning_opportunities"]
        c["winning_opportunities_converted"] = a["winning_opportunities_converted"]
        c["episode_regret_wdl_mean"] = a["episode_regret_wdl_mean"]
        c["native_terminal_certified"] = 0
        c["referee_adjudicated_terminal_games"] = c["executed"]
    return dict(
        by_arm=cards,
        by_opening_arm=summaries(rows, ["cluster", "arm"]),
        raw_statuses=summary["statuses"],
        adjudicated_totals=audit["totals"],
        analysis_reference=reference(D / "OPENSPIEL_ANALYSIS.json"),
        raw_summary_reference=reference(RUN / "openspiel/SUMMARY.json"),
        plan_reference=reference(D / "OPENSPIEL_PLAN.json"),
        protocol_failure=audit["protocol_failure"],
        opening_values_from_saved_evidence=audit["openings"],
        interpretation=audit["interpretation"],
        limitations=audit["limitations"],
        scope="Separate eight-cell opponent panel. All eight raw postgame assertions failed; referee-adjudicated scores are reported separately. Native terminal response bodies were not saved, so native-terminal certification remains unresolved. Reuses two X-winning openings; no empty-board-optimal-play claim.",
    )


def coverage():
    out = []
    for f in FAMILIES:
        rr = [r for r in RECORDS if r["family"] == f]
        out.append(
            dict(
                family=f,
                configurations=sorted({r["lane"] for r in rr}),
                executed_by_phase=dict(Counter(r["phase"] for r in rr)),
                total_executed=len(rr),
                scope="Family label for reporting; not a statistical independence assumption.",
            )
        )
    return out


def export_csv(result):
    sections = [
        ("locked", result["locked"]["by_job"]),
        ("native_family", result["native"]["by_family"]),
        ("native_lane", result["native"]["by_lane"]),
        ("nn7", result["nn7"]["by_comparison"]),
        ("generic_stateless", result["generic_stateless"]["by_lane_cap"]),
        ("generic_stateful", result["generic_stateful"]["by_lane_cap"]),
        ("external", result["external_stateful"]["by_lane_arm"]),
        ("openspiel_referee_adjudicated", result["openspiel"]["by_arm"]),
    ]
    cols = [
        "section",
        "phase",
        "family",
        "lane",
        "model",
        "job",
        "comparison",
        "contrast",
        "arm",
        "engine",
        "x",
        "y",
        "cap",
        "alias",
        "planned",
        "executed",
        "win",
        "draw",
        "loss",
        "censored",
        "protocol_failure",
        "execution_failure",
        "score_disagreement",
        "scored",
        "completed_score",
        "bound_low",
        "bound_high",
        "opening_cluster_count",
        "rows_per_move_ratio",
        "cpu_per_move_ratio",
        "raw_statuses",
        "referee_adjudicated_terminal_games",
        "native_terminal_certified",
    ]
    with (D / "SCORECARDS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for section, cards in sections:
            for card in cards:
                row = {k: card.get(k) for k in cols}
                row["section"] = section
                if "raw_statuses" in card:
                    row["raw_statuses"] = json.dumps(
                        card["raw_statuses"], sort_keys=True
                    )
                row["bound_low"], row["bound_high"] = card["fixed_N_outcome_bounds"]
                ratios = card["candidate_to_reference_per_move_ratios"]
                row["rows_per_move_ratio"] = ratios["rows_per_move"]
                row["cpu_per_move_ratio"] = ratios["cpu_ms_per_move"]
                w.writerow(row)


def main():
    prior_blob = subprocess.check_output(
        [
            "git",
            "show",
            PRIOR_PUBLICATION + ":" + str((D / "RESULTS.json").relative_to(ROOT)),
        ],
        cwd=ROOT,
    )
    require(
        sha_bytes(prior_blob) == PRIOR_RESULTS_SHA,
        "published_prior_aggregate_preserved",
    )
    prior = json.loads(prior_blob)
    weights = lock_checks()
    out = dict(
        schema="quartz_interim150_final_aggregate_v2",
        revision=dict(
            prior_publication_commit=PRIOR_PUBLICATION,
            prior_results_sha256=PRIOR_RESULTS_SHA,
            reason="Add eight separately adjudicated OpenSpiel TTT opponent receipts; preserve all prior primary sections",
        ),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        user_date="2026-12-04 Asia/Seoul",
        source_commit=BASE,
        script_sha=sha_bytes(Path(__file__).read_bytes()),
        mode="fixed_algorithm_adversarial_interim_benchmark",
        weighting_and_source_freeze=weights,
    )
    out["locked"] = aggregate_locked()
    out["native"] = aggregate_native()
    out["nn7"] = aggregate_nn7()
    out["generic_stateless"] = aggregate_generic("generic", False)
    out["generic_stateful"] = aggregate_generic("generic_stateful", True)
    out["external_stateful"] = aggregate_external()
    out["openspiel"] = aggregate_openspiel()
    for section in (
        "locked",
        "native",
        "nn7",
        "generic_stateless",
        "generic_stateful",
        "external_stateful",
    ):
        require(
            out[section] == prior[section],
            "unchanged_previously_published_section_" + section,
        )
    actual = Counter(r["phase"] for r in RECORDS)
    require(dict(actual) == EXPECTED, "all_planned_phases_complete")
    require(
        len({(r["phase"], r["game_id"]) for r in RECORDS}) == len(RECORDS) == 1768,
        "no_duplicate_game_inventory",
    )
    require(
        out["native"]["actual_fits"] + out["nn7"]["actual_fits"] == 234,
        "all_actual_fit_inventory",
    )
    out["inventory"] = dict(
        planned_by_phase=EXPECTED,
        executed_by_phase=dict(actual),
        planned_games=1768,
        executed_game_receipts=1768,
        actual_fits=234,
        raw_postgame_protocol_assertion_failures=8,
        referee_adjudicated_openspiel_terminal_games=8,
        openspiel_native_terminal_receipts_unresolved=8,
        raw_statuses_by_phase={
            phase: dict(
                Counter(
                    r.get("raw_status", r["status"])
                    for r in RECORDS
                    if r["phase"] == phase
                )
            )
            for phase in EXPECTED
        },
        native_fits=230,
        nn7_fits=4,
        teacher_games=64,
        null_games=16,
        stateless_diagnostic_games=144,
        unscored_parity_queries_counted_as_games=0,
        phase_outcomes=summaries(RECORDS, ["phase"]),
        warning="Execution inventory is not a pooled strength statistic.",
    )
    out["six_family_coverage"] = coverage()
    out["statistical_contract"] = dict(
        completed_score="(wins + 0.5 * draws) / scored terminals; conditional on completion",
        fixed_N_bounds="[(W+0.5D)/N, (W+0.5D+unknown)/N], descriptive missing-outcome bounds, not confidence intervals",
        unknown="unadjudicated censored + protocol/rule failures + execution failures + score disagreements",
        adjudication="Eight OpenSpiel raw postgame assertion failures remain explicit. Their saved referee-verified complete outcomes are scored in a separate adjudicated phase and are not simultaneously counted as unknown.",
        independence="Preserve actual opening clusters and configurations. Optimizer seeds, rules variants, replays and aliases are not independent domains.",
        models="Native byte aliases remain separate. Same NN evaluator under different search controllers remains a valid search contrast.",
        timing="Shared host, multiple workers; CPU and NN row costs retained, no isolated latency or speedup claim.",
        scope="No parameter tuning, model selection, new algorithm or MathHarness weight updates in this interim benchmark.",
    )
    out["limitations"] = [
        "Only six family groupings; 23 native configurations are not 23 independent domains.",
        "Locked full C3LI evidence is restricted to Gomoku7; normal-session stateful cross-game evidence tests only the existing generic meta23 subset.",
        "Stateful transport gate is finite archived-root parity, not a universal encoder-equivalence theorem.",
        "Full independent win-four replay exists for locked and NN7 panels; native 23-configuration audit covers receipts/accounting rather than independent full-rule reconstruction.",
        "Two Go native/external scoring disagreements remain unresolved and excluded from admissible wins.",
        "Rapfi SIGABRT is an external execution failure; no strength outcome or successful retry is asserted.",
        "Eight OpenSpiel raw postgame assertions fail due an incorrect native-session terminal-null assumption. Saved complete legal histories support separately labeled referee-adjudicated outcomes; native final response bodies were not saved and native-terminal certification remains unresolved.",
        "OpenSpiel uses two reused X-winning TTT openings; its two native wins are conditional on those winning positions, not victories over optimal empty-board play.",
        "C4/Pons, Hex/MoHex and some rules variants lack compatible arbitrary-history native interfaces; blockers remain explicit.",
        "Tiny, repeated opening panels and two optimizer seeds limit generalization; no automatic promotion is justified.",
    ]
    out["game_receipts"] = RECORDS
    out["verified_input_hashes"] = HASHES
    out["consistency_checks"] = dict(CHECKS)
    out["status"] = "COMPLETE_ACTUAL_EVIDENCE_WITH_EXPLICIT_LIMITATIONS"
    # No final artifact is written until every required phase and consistency gate succeeds.
    blob = (json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    (D / "RESULTS.json").write_bytes(blob)
    export_csv(out)
    print(
        json.dumps(
            dict(
                status=out["status"],
                games=len(RECORDS),
                fits=234,
                results=str(D / "RESULTS.json"),
                results_sha=sha_bytes(blob),
                scorecards_sha=sha_bytes((D / "SCORECARDS.csv").read_bytes()),
                phases={
                    c["phase"]: {
                        k: c[k]
                        for k in (
                            "executed",
                            "win",
                            "draw",
                            "loss",
                            "censored",
                            "execution_failure",
                            "protocol_failure",
                            "score_disagreement",
                        )
                    }
                    for c in out["inventory"]["phase_outcomes"]
                },
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
