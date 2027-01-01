"""Origin152 finite-panel result analysis. Raw receipts stay immutable.
Completion bounds are descriptive; no game-count independence or superiority test.
"""

from common152 import *
import collections, statistics, math, argparse

L = RUN / "learning152"
POLICY = D / "SCORING152.json"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def clamp(x):
    return max(-1.0, min(1.0, x))


def compact_game(path):
    g = read(path)
    s = g["spec"]
    b = g["binding"]
    assert g["candidate_outcome"] in (None, -1, 0, 1)
    if g["candidate_outcome"] is not None:
        assert g["status"] == "completed" and g["native_process"]["exit_code"] == 0
    identity = {
        "lane": s["lane"],
        "config": s["opening"]["state"]["config"],
        "opening_history": s["opening"]["history"],
        "full_history": s["opening"]["history"]
        + [m["chosen"]["move_id"] for m in g["moves"]],
        "model_sha256_by_side": g["model_sha256_by_side"],
        "candidate_player": s["candidate_player"],
    }
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    counters = (
        "restored_nodes",
        "restored_edges",
        "compatible_evaluator_hits",
        "stale_evaluator_hits",
        "historical_visits_imported",
        "retired_offpath_nodes",
        "epoch_forks",
        "promotions",
        "revalidated_nodes",
    )
    memories = {
        side: {
            k: sum(
                m["search"]["memory"].get(k, 0)
                for m in g["moves"]
                if m["current_player"] == side
            )
            for k in counters
        }
        for side in (1, -1)
    }
    # These per-move counters are explicitly kept as raw reported telemetry; some store counters may be cumulative.
    return dict(
        id=g["id"],
        lane=s["lane"],
        kind=s["kind"],
        seed=s["seed"],
        candidate_player=s["candidate_player"],
        opening_id=b["opening_id"],
        status=g["status"],
        outcome=g["candidate_outcome"],
        eligible=g["strength_credit_eligible"],
        alias_control=g["alias_null_control"],
        source=str(path),
        source_sha256=sha(path),
        fingerprint=fingerprint,
        model_shas=g["model_sha256_by_side"],
        moves=len(g["moves"]),
        overlap_encounters=len(g["overlap_encounters"]),
        stop_reason=g["stop_reason"],
        native_cpu_ns=g["native_process"]["cpu_ns"],
        wall_ns=g["complete_game_wall_ns"],
        answered_evaluators=g["answered_physical_evaluator_calls"],
        unknown_evaluators=g["physical_evaluator_calls_unknown"],
        memory_reported_counter_sums=memories,
    )


def finite_counts(rows):
    outcomes = [r["outcome"] for r in rows if r["outcome"] is not None]
    n = len(rows)
    u = n - len(outcomes)
    w = outcomes.count(1)
    l = outcomes.count(-1)
    d = outcomes.count(0)
    return dict(
        n=n,
        wins=w,
        losses=l,
        draws=d,
        unresolved=u,
        completed_margin=mean(outcomes),
        margin_lower=(sum(outcomes) - u) / n if n else None,
        margin_upper=(sum(outcomes) + u) / n if n else None,
        score_completed=(w + 0.5 * d) / len(outcomes) if outcomes else None,
    )


def strength(rows, kind, policy):
    raw = [r for r in rows if r["kind"] == kind]
    eligible = [r for r in raw if r["eligible"]]
    groups = collections.defaultdict(list)
    for r in eligible:
        groups[r["fingerprint"]].append(r)
    dedup = []
    for fp, group in groups.items():
        if len({(r["status"], r["outcome"]) for r in group}) != 1:
            # Preserve inconsistent repeat outcomes as unresolved, never cherry-pick a successful replicate.
            r = dict(group[0], outcome=None, status="inconsistent_repeat")
        else:
            r = dict(group[0])
        r["duplicate_ids"] = [x["id"] for x in group]
        dedup.append(r)
    by_lane = {
        lane: finite_counts([r for r in dedup if r["lane"] == lane])
        for lane in policy["families"]
    }
    by_family = {}
    for fam in sorted(set(policy["families"].values())):
        members = [
            v
            for lane, v in by_lane.items()
            if policy["families"][lane] == fam and v["n"]
        ]
        by_family[fam] = dict(
            eligible_lanes=len(members),
            lower=mean(x["margin_lower"] for x in members) if members else -1.0,
            upper=mean(x["margin_upper"] for x in members) if members else 1.0,
            completed_margin=mean(
                x["completed_margin"]
                for x in members
                if x["completed_margin"] is not None
            ),
        )
    lower = mean(x["lower"] for x in by_family.values())
    upper = mean(x["upper"] for x in by_family.values())
    score = max(0.0, lower) + min(0.0, upper)
    return dict(
        raw=finite_counts(raw),
        eligible_raw=finite_counts(eligible),
        unique=finite_counts(dedup),
        alias_null_controls=sum(x["alias_control"] for x in raw),
        semantic_duplicate_rows=len(eligible) - len(dedup),
        lanes=by_lane,
        families=by_family,
        family_balanced_margin_lower=lower,
        family_balanced_margin_upper=upper,
        priority_score=clamp(score),
        components=sorted({"game:" + kind + ":" + r["fingerprint"] for r in eligible}),
        missing_family_rule="No eligible contrast in a family gives unknown [-1,1], not zero performance.",
        independent_trials_claim=False,
    )


def analyze():
    policy = read(POLICY)
    panel = read(L / "PANEL152.json")
    fits = []
    teachers = {}
    epochs = {}
    for lane in policy["families"]:
        tp = L / "teachers" / (lane + ".json")
        t = read(tp)
        pairs = collections.defaultdict(dict)
        for q in t["queries"]:
            pairs[q["root_id"]][q["arm"]] = q
        tv = []
        dv = []
        mem = collections.Counter()
        evaluators = collections.Counter()
        for q in t["queries"]:
            evaluators[q["arm"]] += q["search"]["evaluator_calls"]
            if q["arm"] == "M":
                for k in (
                    "restored_nodes",
                    "restored_edges",
                    "stale_evaluator_hits",
                    "historical_visits_imported",
                    "epoch_forks",
                ):
                    mem[k] += q["search"]["memory"].get(k, 0)
        for pair in pairs.values():
            assert set(pair) == {"B", "M"}
            a, b = pair["B"]["target"], pair["M"]["target"]
            tv.append(0.5 * sum(abs(x - y) for x, y in zip(a["policy"], b["policy"])))
            dv.append(abs(a["value"] - b["value"]))
        teachers[lane] = dict(
            queries=len(t["queries"]),
            paired_roots=len(pairs),
            changed_policy=sum(x > 1e-7 for x in tv),
            policy_tv_mean=mean(tv),
            value_difference_mean=mean(dv),
            evaluators=dict(evaluators),
            reported_M_memory_counter_sums=dict(mem),
            source_sha256=sha(tp),
        )
        for p in sorted((L / "models" / lane).glob("*/*.fit.json")):
            f = read(p)
            assert (
                f["status"] == "completed"
                and f["updates"] == 48
                and sha(f["model_path"]) == f["final_sha256"]
            )
            fits.append(
                {
                    k: f[k]
                    for k in (
                        "lane",
                        "seed",
                        "arm",
                        "initial_sha256",
                        "final_sha256",
                        "model_alias_init",
                        "parameter_delta_l2",
                        "updates",
                        "train_cpu_ns",
                        "heldout_fixed_diagnostics",
                    )
                }
                | {"receipt": str(p), "receipt_sha256": sha(p)}
            )
        ep = L / "epochs" / (lane + ".json")
        e = read(ep)
        epochs[lane] = dict(
            status=e["status"],
            updates=e["actual_fit_updates"],
            initial=e["initial_sha256"],
            final=e["final_sha256"],
            native_exit=e["native_process"]["exit_code"],
            after_memory=e["after"]["memory"],
            work_tokens=e["after"]["work_tokens_used"],
            physical_evaluators=e["after"]["evaluator_calls"],
            source_sha256=sha(ep),
        )
    games = [compact_game(p) for p in sorted((L / "games").glob("*/*.json"))]
    from learning152 import game_specs, game_id

    expected = {game_id(spec) for spec in game_specs(list(policy["families"]))}
    actual = [g["id"] for g in games]
    assert len(actual) == len(set(actual)) and set(actual) == expected, (
        "Missing/extra planned game receipts; no partial-panel strength credit"
    )
    assert len(expected) == 276 and len(fits) == 92 and len(epochs) == 23
    strengths = {kind: strength(games, kind, policy) for kind in ("weight", "search")}
    cost = read(D / "COST152.json") if (D / "COST152.json").exists() else None
    cost_credit = None
    if cost:
        pairs = [r for r in cost["pairs"] if r["arm"] == "adaptive"]
        cells = collections.defaultdict(list)
        for p in pairs:
            cells[(p["lane"], p["context"])].append(p["all_in_cpu_ratio"])
        lane_logs = collections.defaultdict(list)
        for (lane, ctx), values in cells.items():
            lane_logs[lane].append(math.log2(statistics.median(values)))
        family_logs = collections.defaultdict(list)
        for lane, values in lane_logs.items():
            family_logs[policy["families"][lane]].append(mean(values))
        balanced = mean(mean(v) for v in family_logs.values())
        complete = (
            cost["executed"] == 828
            and cost["statuses"] == {"COMPLETED": 828}
            and len(pairs) == 207
        )
        components = []
        for p in pairs:
            for ident in (p["baseline_cell"], p["arm_cell"]):
                components.append("cost-cell:" + ident)
        cost_credit = dict(
            family_mean_log2_ratios={k: mean(v) for k, v in family_logs.items()},
            family_balanced_mean_log2_ratio=balanced,
            complete=complete,
            priority_score=clamp(-balanced / 4) if complete else 0.0,
            components=sorted(set(components)),
            matched_accuracy_or_strength=False,
        )
    phase_costs = []
    for p in sorted((L / "phase_runs").glob("*.json")):
        r = read(p)
        phase_costs.append(
            dict(
                stage=r["stage"],
                workers=r["workers"],
                wall_ns=r["wall_ns"],
                process_tree_cpu_ns=sum(
                    x.get("job_cost", {}).get("process_tree_cpu_ns", 0)
                    for x in r["results"]
                ),
                failed_jobs=len(r["failures"]),
                path=str(p),
                sha256=sha(p),
            )
        )
    result = dict(
        schema="origin152_results/v1",
        binary_sha256=sha(RUN / "mcts_demo152"),
        panel_sha256=sha(L / "PANEL152.json"),
        scoring_policy_sha256=sha(POLICY),
        source_commit=git("rev-parse", "HEAD"),
        counts=dict(
            lanes=len(teachers),
            teacher_queries=sum(x["queries"] for x in teachers.values()),
            actual_fits=len(fits),
            updated_fits=sum(not f["model_alias_init"] for f in fits),
            epoch_verified=sum(
                e["status"] == "implementation_verified" and e["native_exit"] == 0
                for e in epochs.values()
            ),
            weight_games=sum(x["kind"] == "weight" for x in games),
            search_games=sum(x["kind"] == "search" for x in games),
        ),
        teachers=teachers,
        fits=fits,
        epochs=epochs,
        games=games,
        strength=strengths,
        cost_priority=cost_credit,
        cost_summary=cost["summary"] if cost else None,
        phase_costs=phase_costs,
        caveats=[
            "Bootstrap teacher labels are not terminal outcome supervision.",
            "Fresh-memory search changes traversal scheduling; no cold-trace identity claim.",
            "Summed raw store telemetry can contain cumulative counters; use per-response meaning.",
            "Six-family balancing controls configured lane multiplicity, not unobserved game population.",
            "Two opening families and matched seeds are dependent pilot units.",
            "No practical default promotion is inferred solely from fit loss or positive finite margin.",
        ],
    )
    write(D / "RESULTS152.json", result)
    return result


def selftest():
    assert finite_counts([{"outcome": 1}, {"outcome": None}])["margin_lower"] == 0.0
    assert finite_counts([{"outcome": -1}, {"outcome": None}])["margin_upper"] == 0.0
    p = {"families": {"a": "one", "b": "two"}}
    rows = [
        dict(
            kind="weight",
            eligible=True,
            fingerprint="x",
            status="completed",
            outcome=1,
            id="a1",
            lane="a",
            alias_control=False,
            source_sha256="h",
        )
    ]
    s = strength(rows, "weight", p)
    assert s["family_balanced_margin_lower"] == 0.0 and s["priority_score"] == 0.0
    print("analysis synthetic completion-bound checks passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        r = analyze()
        print(json.dumps(r["counts"]))
        print(
            json.dumps(
                {
                    k: {
                        q: v
                        for q, v in x.items()
                        if q
                        in (
                            "raw",
                            "eligible_raw",
                            "unique",
                            "family_balanced_margin_lower",
                            "family_balanced_margin_upper",
                            "priority_score",
                        )
                    }
                    for k, x in r["strength"].items()
                }
            )
        )
