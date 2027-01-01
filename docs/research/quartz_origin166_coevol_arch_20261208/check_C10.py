#!/usr/bin/env python3
"""Independent verifier for Origin166 C10."""

import json
from pathlib import Path

import common166 as C

DRAFTS = C.RUN / "pending_stage_drafts"
pred = C.read(C.D / "PREDICTIONS166.json")
conv = C.read(C.D / "CONVERGENCE166.json")
dry = C.read(DRAFTS / "HARNESS_DRY166.json")

ok = bool(
    pred["counts"]["total"] == 15
    and pred["counts"]["untested"] == 0
    and dry["current_candidates"] == 20
    and dry["historical_contexts"]["retained166_contexts"] == 1271
    and dry["max_kl"] <= 0.025 + 1e-12
    and dry["original_P2_promoted"] is False
    and dry["judgments_enter_scores"] is False
    and conv["lines"]["P2"]["verdict"] == "outside"
)
out = dict(
    schema="origin166_stage_check/v1",
    stage="C10",
    predictions_counts=pred["counts"],
    round_verdict=conv["round_verdict"],
    exploring_lines=conv["exploring_lines"],
    harness_dry=dict(
        candidates=dry["current_candidates"],
        contexts=dry["historical_contexts"]["retained166_contexts"],
        admitted_events=dry["admitted_events"],
        diagnostic_events=dry["diagnostic_events"],
        max_kl=dry["max_kl"],
        original_P2_promoted=dry["original_P2_promoted"],
    ),
    **{"pass": ok},
)
C.write(DRAFTS / "C10_CHECK.json", out)
print(
    "CHECK_C10:",
    out["pass"],
    "contexts:",
    dry["historical_contexts"]["retained166_contexts"],
    "max_kl:",
    round(dry["max_kl"], 6),
    flush=True,
)
assert out["pass"], out
