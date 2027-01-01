"""Aggregate the frozen Origin151 receipts without new searches or training."""

from pathlib import Path
from dataclasses import asdict
from collections import defaultdict, Counter
import json
from common151 import D, RUN, sha, read, write
from outcomes151 import Outcome, tally, context_cards, digest


def family(lane):
    if lane == "tictactoe":
        return "TTT"
    if lane.startswith("go") and not lane.startswith("gomoku"):
        return "Go"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "Gomoku"
    if lane.startswith("chess"):
        return "Chess"
    if lane == "gravity_connect4":
        return "Connect4"
    if lane == "hex5":
        return "Hex"
    raise ValueError(lane)


def compact(v):
    return {k: x for k, x in v.items() if k not in ("components", "status_counts")}


def aggregate():
    arena = read(RUN / "native/ARENA151.json")
    native = []
    fresh = []
    excluded = []
    lineage = []
    for a in arena["results"]:
        assert a["status"] == "completed"
        for i, g in enumerate(a["games"]):
            rid = f"native:{a['lane']}:{a['seed']}:{a['contrast']}:{g['family']}:{int(g['swap'])}"
            alias = a["byte_alias"]
            status = (
                "alias" if alias else ("validated" if g["terminal"] else "unresolved")
            )
            reason = (
                "byte_identical_models"
                if alias
                else ("native_terminal" if g["terminal"] else "ply_censored")
            )
            component = g["initial_history_sha"]
            r = asdict(
                Outcome(
                    rid,
                    family(a["lane"]),
                    a["lane"],
                    a["contrast"],
                    component,
                    status,
                    reason,
                    int(g["candidate_wdl"]) if status == "validated" else None,
                ).validate()
            )
            native.append(r)
            if not g["historical_action_sequence_overlap"]:
                fresh.append(r)
            else:
                excluded.append(rid)
            lineage.append(
                {
                    "receipt_id": rid,
                    "opening_seed": g["family"],
                    "optimizer_seed": a["seed"],
                    "initial_history_sha": component,
                    "model_hashes": a["model_hashes"],
                    "historical_action_sequence_overlap": g[
                        "historical_action_sequence_overlap"
                    ],
                }
            )
    assert len(native) == 552 and len(excluded) == 12
    ns = {
        c: compact(tally([r for r in native if r["contrast"] == c]))
        for c in sorted({r["contrast"] for r in native})
    }
    fs = {c: compact(tally([r for r in fresh if r["contrast"] == c])) for c in ns}
    fcards = []
    for fam in sorted({r["family"] for r in native}):
        for c in ns:
            fcards.append(
                {
                    "family": fam,
                    "contrast": c,
                    **compact(
                        tally(
                            [
                                r
                                for r in native
                                if r["family"] == fam and r["contrast"] == c
                            ]
                        )
                    ),
                }
            )
    checks = read(RUN / "native/PANEL_AND_TARGETS151.json")
    for c in ns:
        s = checks["exclude_one_reused_old_test_root"][c]
        assert fs[c]["planned_nonalias"] == s["total"]
        assert abs(fs[c]["finite_panel_score_bounds"][0] - s["score_lower"]) < 1e-12
        assert abs(fs[c]["finite_panel_score_bounds"][1] - s["score_upper"]) < 1e-12
    nn7 = []
    nn_sources = []
    jobs = read(RUN / "nn7/POST_JOBS.json")
    for job in jobs:
        p = RUN / "nn7" / (job["id"] + ".jsonl")
        nn_sources.append(p)
        raw = [json.loads(x) for x in p.read_text().splitlines()]
        assert len(raw) == 16
        for i, g in enumerate(raw):
            assert not g["protocol_failure"]
            alias = job["contrast"] == "sampler" or (
                "balanced" in job["id"] and job["contrast"] == "controller"
            )
            status = "alias" if alias else "validated"
            reason = (
                "tensor_identity_null_control"
                if job["contrast"] == "sampler"
                else ("duplicate_tensor_checkpoint" if alias else "natural_terminal")
            )
            nn7.append(
                asdict(
                    Outcome(
                        "nn7:" + job["id"] + ":" + str(i),
                        "Gomoku",
                        "NN7",
                        job["contrast"],
                        g["opening_id"],
                        status,
                        reason,
                        None if alias else int(2 * g["x_score"] - 1),
                    ).validate()
                )
            )
    assert len(nn7) == 160
    nn_cards = {
        c: compact(tally([r for r in nn7 if r["contrast"] == c]))
        for c in ("teacher", "sampler", "controller")
    }
    na = read(RUN / "nn7/ANALYSIS151.json")
    for c, key in [
        ("teacher", "learning_teacher"),
        ("controller", "controller_distinct_checkpoints"),
    ]:
        assert (
            nn_cards[c]["W"] == na[key]["win"] and nn_cards[c]["L"] == na[key]["loss"]
        )
    cost = []
    for g in [
        json.loads(x) for x in (RUN / "cost151/games.jsonl").read_text().splitlines()
    ]:
        assert g["policy_alias"] and g["route_arm"] == "baseline"
        cost.append(
            asdict(
                Outcome(
                    "cost:" + g["cell_id"],
                    family(g["lane"]),
                    g["lane"],
                    g["contrast"],
                    g["opening_id"],
                    "alias",
                    "route_is_baseline",
                    None,
                ).validate()
            )
        )
    assert len(cost) == 46
    ea = read(D / "EXTERNAL_AUDIT151.json")
    external = []
    external_meta = []
    for x in ea["receipts"]:
        p = Path(x["path"])
        assert sha(p) == x["sha256"]
        g = read(p)
        c = g["cell"]
        known = g["status"].startswith("TERMINAL_")
        r = asdict(
            Outcome(
                "external:" + c["id"],
                family(c["lane"]),
                c["lane"],
                c["arm"] + "_vs_" + c["engine"],
                digest(g["opening"]),
                "validated" if known else "unresolved",
                g["status"],
                int(g["native_wdl"]) if known else None,
            ).validate()
        )
        external.append(r)
        external_meta.append(
            {
                "receipt_id": r["receipt_id"],
                "arm": c["arm"],
                "engine": c["engine"],
                "opponent_search_moves": sum(
                    m.get("actor") == "opponent" for m in g["moves"]
                )
                if all("actor" in m for m in g["moves"])
                else None,
                "source": str(p),
                "sha256": x["sha256"],
            }
        )
    assert len(external) == 68 and not ea["errors"]
    ecard = {
        arm: compact(
            tally([r for r in external if r["contrast"].startswith(arm + "_vs_")])
        )
        for arm in ("baseline", "candidate")
    }
    sources = [
        RUN / "native/ARENA151.json",
        RUN / "native/ANALYSIS151.json",
        RUN / "native/OPENING_IDENTITY151.json",
        RUN / "native/PANEL_AND_TARGETS151.json",
        RUN / "native/TRAIN151.json",
        RUN / "native/CERTIFICATES.json",
        RUN / "nn7/ANALYSIS151.json",
        RUN / "nn7/FITS.json",
        RUN / "nn7/FIT_IDENTITY_AUDIT.json",
        RUN / "nn7/POST_JOBS.json",
        RUN / "cost151/games.jsonl",
        D / "COST151_AUDIT.json",
        D / "EXTERNAL_AUDIT151.json",
        D / "EXTERNAL_EXPOSURE151.json",
    ] + nn_sources
    normalized = {
        "schema": "origin151_normalized_outcomes_v1",
        "native": native,
        "native_fresh": fresh,
        "native_excluded_reused_old_test": excluded,
        "native_lineage": lineage,
        "nn7": nn7,
        "cost": cost,
        "external": external,
        "external_lineage": external_meta,
        "component_scope": "Opening/history clusters; optimizer seeds/colors/checkpoint repeats averaged within context. Neither full-state orbit independence nor statistical independence is asserted.",
    }
    write(D / "NORMALIZED_OUTCOMES151.json", normalized)
    out = {
        "schema": "origin151_frozen_evidence_scorecard_v1",
        "counts": {
            "native_fits": 138,
            "nn7_fits": 6,
            "native_distinct_model_bytes": 98,
            "nn7_distinct_tensor_states": 4,
            "native_post_games": 552,
            "nn7_teacher_games": 80,
            "nn7_post_games": 160,
            "cost_route_games": 46,
            "external_game_receipts": 68,
            "external_finished_terminal_games": 48,
            "external_runtime_failures": 3,
            "all_actual_game_receipts": 906,
            "cost_calibration_queries": 552,
            "cost_heldout_queries": 828,
        },
        "native_full": ns,
        "native_fresh_sensitivity": fs,
        "native_family_cards": fcards,
        "nn7": nn_cards,
        "cost_route": compact(tally(cost)),
        "external_by_arm": ecard,
        "external_by_family": ea["by_family"],
        "native_training": {
            k: read(RUN / "native/ANALYSIS151.json")[k]
            for k in (
                "root_rows",
                "usable_aux_rows",
                "training_costs",
                "guard_summary",
                "certificate_scope",
            )
        },
        "nn7_details": {
            k: na[k]
            for k in (
                "data_counts",
                "learning_teacher",
                "controller_distinct_checkpoints",
                "model_tensor_alias_pairs",
                "actual_post_replay",
            )
        },
        "cost_lanes": read(D / "COST151_AUDIT.json")["lanes"],
        "external_exposure": read(D / "EXTERNAL_EXPOSURE151.json"),
        "limitations": [
            "All censor intervals are descriptive finite-panel identification bounds, not confidence intervals.",
            "Native contrast B uses the same new helper, initialization, seeds and root targets; it is not the old B1507 binary.",
            "Native 23 configurations comprise six families, with correlated rule variants and repeated tensor models.",
            "Native LC151 rescue versus S5R does not establish superiority to B, nor isolate the signed contrast from its root-step guard.",
            "NN7 teacher-generated data did not demonstrate learning improvement; search-controller result is a separate contrast.",
            "External games use frozen B1507 evaluators for both native arms, not LC151 weights.",
            "All four external wins end before an opponent search move; do not credit general engine strength.",
            "The all-baseline cost routing produces no strength-eligible contrast.",
            "Unique receipts do not imply independent evidence; no global pooled win rate is defined.",
        ],
        "sources": [{"path": str(p), "sha256": sha(p)} for p in sources],
        "normalized_sha256": sha(D / "NORMALIZED_OUTCOMES151.json"),
    }
    write(D / "SCORECARD151.json", out)
    print(
        json.dumps(
            {
                "counts": out["counts"],
                "native": ns,
                "nn7": nn_cards,
                "cost_route": out["cost_route"],
                "scorecard_sha": sha(D / "SCORECARD151.json"),
                "normalization_sha": sha(D / "NORMALIZED_OUTCOMES151.json"),
            },
            ensure_ascii=False,
        )
    )
    return out


if __name__ == "__main__":
    aggregate()
