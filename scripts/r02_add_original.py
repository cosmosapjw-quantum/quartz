#!/usr/bin/env python3
"""Append the original-motivation rows (first commit README and the theory document) to lineage.jsonl,
each mapped to its consumer in the S code as recorded in drift.md, plus the K-R02 candidate row."""
import json
import subprocess as sp
import sys
from pathlib import Path

S = Path.home() / "quantum/research/quartz_v12_convergence_20261215"
OUT = Path(sys.argv[1])
FIRST = "15f3a1986a00d548d3da56dab8233b336e931aee"
theory = sp.run(["git", "log", "--diff-filter=A", "--format=%h", "--", "docs/QUARTZ_THEORY.md"], cwd=S, capture_output=True, text=True).stdout.split()
rows = [
    {"id": "original:q_uncertainty", "scope": "original", "kind": "concept", "name": "Q-value uncertainty",
     "consumer": "src/mcts/observer166.rs:ObserverPrediction166 (std, q10/q50/q90, p_flip); src/mcts/quartz.rs (sigma_q)",
     "status": "kept", "source": f"README.md@{FIRST[:12]}"},
    {"id": "original:adaptive_stopping_pflip", "scope": "original", "kind": "concept", "name": "adaptive stopping by P_flip",
     "consumer": "src/mcts/quartz.rs:QuartzController::should_stop (HaltMode); production quartz_prod never stops early under HardBudget (controller166.rs QuartzProd arm)",
     "status": "drifted: not active in production", "source": f"README.md@{FIRST[:12]}"},
    {"id": "original:root_risk", "scope": "original", "kind": "concept", "name": "root risk",
     "consumer": "p_flip; src/mcts/coevol166.rs:tactical_safe_veto173, select_best_safe_edge173", "status": "kept, extended", "source": f"README.md@{FIRST[:12]}"},
    {"id": "original:prior_refresh", "scope": "original", "kind": "concept", "name": "prior refresh",
     "consumer": "src/mcts/select.rs:compute_quartz_policy_adjustment (PenaltyMode refresh branches)", "status": "kept in the select path", "source": f"README.md@{FIRST[:12]}"},
    {"id": "original:zero_tunable", "scope": "original", "kind": "concept", "name": "zero-tunable",
     "consumer": "global design constants in controller166.rs decision laws; no per-game tuning (spec invariant shared_architecture)",
     "status": "drifted: fixed design constants, no per-game tuning", "source": f"README.md@{FIRST[:12]}"},
    {"id": "original:theory_doc", "scope": "original", "kind": "document", "name": "docs/QUARTZ_THEORY.md",
     "status": "reference", "source": f"docs/QUARTZ_THEORY.md (first added in {theory[-1] if theory else 'unknown'})"},
    {"id": "K-R02", "scope": "v12conv", "kind": "new_candidate", "name": "event-sourced candidate ledger with hash-chained withdrawals",
     "parents": ["opt:history:c14", "origin174:mathharness_weights"],
     "new_element": "hash-chained append-only events folded by every consumer (gate, MathHarness weights, reports) before use",
     "kept_components": ["history.jsonl unchanged", "clone-normalized weights"],
     "removed_failure": "a CPU-only acceptance flag read as success after the GPU path failed",
     "expected_effect": "withdrawn candidates stop earning success mass; no change to the search",
     "falsification": "C03 tests: reuse after withdrawal, chain tampering, withdrawal without refs must be rejected",
     "status": "proposed", "source": "R02 withdrawal_design.md"},
]
with OUT.open("a") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
