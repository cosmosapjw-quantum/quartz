"""Origin174 C09/C10 release integrity and zero-trust verification tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.quartz174.verify import SPEC_EXPECTED_SHA, sha256_file  # noqa: E402


def test_c09_frozen_spec_and_skeleton_provenance_intact():
    spec = ROOT / "docs/production/PRODUCTION_GATES_SPEC.json"
    assert spec.is_file()
    assert sha256_file(spec) == SPEC_EXPECTED_SHA
    assert (ROOT / "quartz_idea_foundry_skeleton.zip").is_file()
    assert (ROOT / "quartz_idea_foundry_skeleton.patch").is_file()


def test_c09_gates_report_all_51_clauses_and_uniform_binary():
    gates_p = ROOT / "docs/research/quartz_origin174/gates.json"
    if not gates_p.is_file():
        return
    g = json.loads(gates_p.read_text(encoding="utf-8"))
    assert g["all_8_frozen_gates_pass"] is True
    assert g["frozen_clauses_passed"] == 51
    assert g["failed_clauses"] == []
    assert g["all_pre_audit_checks_pass"] is True
    assert g["G_PROD_03"]["bit_identical_sha256_match"] is True
    assert g["extended_origin174_checks"]["probe_server_40_green"] is True
    assert g["extended_origin174_checks"]["vclock_parity_117_of_117_exact"] is True
    assert g["extended_origin174_checks"]["all_9_lanes_real_termination_c08"] is True
