"""Reconcile the planned second window, preserve diagnostics, credit once."""

import collections
import json
from common154 import D, RUN, read, write, sha, checkpoint
import harness154 as H
import credit154
from mutation_reserve154 import replication_admission


def close():
    r = read(D / "RESULTS154.json")
    assert r["windows"] == 2 and r["cost_cells"] == 2944
    assert r["fixed_logical_equal_contrasts"] == 1472
    pairs = read(D / "COST_PAIRS154_ALL.json")
    groups = collections.defaultdict(list)
    for p in pairs:
        if p["comparison"] in ("M/F", "G/F"):
            groups[
                tuple(
                    p[k] for k in ("lane", "context", "cap", "resource", "comparison")
                )
            ].append(p)
    diagnostics = []
    for key, rows in sorted(groups.items()):
        rows.sort(key=lambda x: x["window"])
        assert [x["window"] for x in rows] == [0, 1]
        gains = [x["cpu_saving_ns_per_query"] for x in rows]
        diagnostics.append(
            {
                "lane": key[0],
                "context": key[1],
                "cap": key[2],
                "resource": key[3],
                "comparison": key[4],
                "window_gains_ns_per_query": gains,
                "plugin_diagnostic": replication_admission(gains),
                "pair_id_sha256": {x["id"]: x["pair_sha256"] for x in rows},
            }
        )
    write(
        D / "REPLICATION_DIAGNOSTIC154.json",
        {
            "schema": "origin154_complete_pipeline_empirical_hull_diagnostic/v1",
            "plan_sha256": sha(D / "PLAN154.json"),
            "source_sha256": sha(D / "COST_PAIRS154_ALL.json"),
            "reserve_code_sha256": sha(D / "mutation_reserve154.py"),
            "scope": "Post-outcome plug-in diagnostic on two observed windows, not a deployed policy, population estimate or future-coverage certificate.",
            "outer_selection_cost": "No selector was executed. A future selector must charge its incremental CPU; zero cost is not established here.",
            "internal_gate_scope": "G pipeline costs include the always-paid gate even on internal bypass; this is complete G/M versus F selection before paying candidate-pipeline costs.",
            "semantic_contexts": len(diagnostics),
            "rows": diagnostics,
        },
    )
    table = [
        "| Resource | Contrast | Window 0 | Window 1 | Pooled |",
        "|---|---|---:|---:|---:|",
    ]
    for resource in ("fixed_logical", "cpu"):
        for comparison in ("M/F", "G/F", "Z/F", "G/M"):
            x = r["cost"][resource][comparison]
            table.append(
                f"| {resource} | {comparison} | {x['windows']['0']:.9f} | {x['windows']['1']:.9f} | {x['macro_cpu_geomean_ratio']:.9f} |"
            )
    text = (
        """# C08 — second timing window and once-only empirical allocation

Both prospectively declared serial windows completed:2,944 cost cells and1,472 fixed-logical paired contrasts. Every fixed-logical comparison has exact policy/chosen-move/root-value equivalence. The second window ran after external engines, learning and reviewer computations were stopped. Models, gate, panel, calibrated thresholds, native binary and scientific driver remained frozen. The analyzer change only adds per-observation memory max/mean and an explicit warning against summing gauges as unique memory; the first-window source/output bytes are preserved.

The numbers below are equal-lane-within-family, equal-six-family geometric CPU ratios. Shared states, model identities and baselines make these descriptive repeated measurements, not independent trials or confidence bounds.

"""
        + "\n".join(table)
        + """

The184 student fits and368 native games are the same prospective outcomes as C07 and are not rerun or relabeled as a replication. The76 external diagnostic games are retained separately. All-in CPU means the declared native wait4 lifetime plus per-cell Python CPU; setup, training and phase orchestration have separate execution receipts. Equal native thresholds are not equal realized full-process CPU or a quality guarantee.

## N154-C08: complete-pipeline selection over a timing-environment hull

For complete candidate pipeline A=G or M versus complete F, let Delta_w be the true net gain in environment w. An outer randomized choice d of the entire candidate pipeline before its costs are incurred has worst gain d min_w Delta_w over the convex hull of those environments, after actually common outer-selection costs cancel. Any additional selector cost relative to bare F must also be subtracted. The deployed internal154 gate has a different expression d(C_F-C_M)-g because its own cost is paid even on bypass.

`replication_admission` implements the finite-environment choice; `paid_query_gate_gain` preserves the always-paid internal cost. The exact-rational checks and historical novelty boundary are in MUTATION_CLOSE154.md/json. REPLICATION_DIAGNOSTIC154.json applies the former only as a post-outcome diagnostic to the two observed windows. Those noisy observations do not establish deployment coverage, confidence or positive expected savings. No154 runtime policy changes.

## MathHarness update

The frozen NUMERICS154 score rules now consume both cost windows exactly once, plus the three existing learning contrasts and five eligible native-game contrasts. `credit154.py` authenticates every raw identity before updating priorities and refuses mismatched or duplicate exact-context credits. The explicit bookkeeping mapping associates composite M with N154-R03, G with N154-R05 and D with N154-R04; it is not a claim that each named subcomponent has an independently identified causal effect.

Cost, held-out base CE+MSE and completion-interval strength remain separate contexts. Z/F and G/M remain diagnostic to avoid adding more overlapping contrast increments; hinge/proxy changes do not earn a second learning increment. External absolute opponent outcomes remain diagnostic. Negative, zero and aliased observations remain preserved. CREDIT_PLAN154.json, CREDIT_RECEIPT154.json and before/after snapshots record the actual application; stage completion itself receives no performance credit. The proposal distribution remains80% softmax plus20% uniform exploration, not a calibrated probability of scientific truth.
"""
    )
    (D / "C08.md").write_text(text)
    candidate = next(
        c
        for c in read(D / "MUTATION_CLOSE154.json")["candidates"]
        if c["id"] == "N154-C08"
    )
    H.update("C08", candidate, "numerically_checked", D / "C08.md")
    receipt = credit154.apply()
    s = read(RUN / "STATE154.json")
    for c in s["criteria"]:
        if c["id"] == "science":
            c["status"] = "completed_pending_final_independent_review"
    s["evidence_log"].append(
        {
            "event": "both_windows_and_credits",
            "results_sha256": sha(D / "RESULTS154.json"),
            "credit_receipt_sha256": sha(D / "CREDIT_RECEIPT154.json"),
        }
    )
    s["next"] = (
        "C09 final independent evidence review and backup-only restore rehearsal"
    )
    write(RUN / "STATE154.json", s)
    return checkpoint(
        "C08", "Replicate 2944 full-CPU cells and apply frozen evidence scores once"
    )


if __name__ == "__main__":
    close()
