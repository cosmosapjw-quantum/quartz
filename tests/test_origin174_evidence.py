"""C01: Fault-injection negative tests for tools/quartz174/verify.py plus preserved Origin173 red test."""

from pathlib import Path
import copy
import hashlib
import json
import subprocess
import sys

import pytest

W = Path(__file__).resolve().parents[1]
SPEC = W / "docs/production/PRODUCTION_GATES_SPEC.json"
VERIFY_PY = W / "tools/quartz174/verify.py"
PROBE_PY = W / "docs/production/origin174/probe_server.py"
Q173_BIN = Path(
    "/home/cosmosapjw/quantum/research/quartz_origin173_prod_release_20261214_run/target/release/mcts_demo"
)

REQUIRED_LANES = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_valid_fixture(tmp_path: Path):
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    bin_f = tmp_path / "mcts_demo"
    bin_f.write_bytes(b"fake-release-binary-v174")
    bin_sha = sha(bin_f)

    ev_f = tmp_path / "model.pt"
    ev_f.write_bytes(b"fake-weights-bytes")
    ev_sha = sha(ev_f)

    pairs_f = tmp_path / "arena_pairs.jsonl"
    rows = []
    for lane in REQUIRED_LANES:
        for swap in (False, True):
            rows.append(
                {
                    "suite": "suite_primary",
                    "lane": lane,
                    "pair": 0,
                    "swap": swap,
                    "terminal": True,
                    "outcome_category": "win" if not swap else "draw",
                    "result_a": 1.0 if not swap else 0.0,
                    "evaluator_sha256_a": ev_sha,
                    "evaluator_sha256_b": ev_sha,
                }
            )
    pairs_f.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Populate all 51 clauses with passing values matching spec operators
    clauses = {}
    for gid, gdef in spec["gates"].items():
        for cid, cdef in gdef["clauses"].items():
            op = cdef["op"]
            th = cdef["value"]
            if op == "==":
                val = th
            elif op == "<=":
                val = th - 1e-6 if isinstance(th, float) else th
            elif op == ">=":
                val = th + 1e-6 if isinstance(th, float) else th
            else:
                val = th
            clauses[f"{gid}.{cid}"] = val

    manifest = {
        "schema": "origin174_verify_manifest/v1",
        "spec_sha256": sha(SPEC),
        "binary_path_rel": "mcts_demo",
        "binary_sha256": bin_sha,
        "file_hashes": {
            "mcts_demo": bin_sha,
            "model.pt": ev_sha,
            "arena_pairs.jsonl": sha(pairs_f),
        },
        "gate_observations": {"binary_sha256": bin_sha, "clauses": clauses},
        "test_receipt": {
            "binary_sha256": bin_sha,
            "suites": {
                k: {"passed": 10, "failed": 0}
                for k in (
                    "rust_origin174",
                    "rust_release",
                    "rust_idea_foundry",
                    "pytest_origin174",
                    "pytest_audit",
                    "pytest_full",
                )
            },
        },
        "arena_receipt": {
            "binary_sha256": bin_sha,
            "pairs_jsonl_rel": "arena_pairs.jsonl",
            "evaluators": {
                "suite_primary": {
                    "file_rel": "model.pt",
                    "sha256": ev_sha,
                    "arm_a_loaded_sha256": ev_sha,
                    "arm_b_loaded_sha256": ev_sha,
                }
            },
        },
        "audit_receipt": {
            "binary_sha256": bin_sha,
            "p0_unresolved": 0,
            "p1_unresolved": 0,
            "p2_unresolved": 0,
            "independent_reviewer_present": True,
            "verdict": "APPROVED",
        },
    }
    return manifest, tmp_path


def run_cli(manifest: dict, raw_dir: Path, tmp_path: Path, name: str = "manifest.json"):
    mp = tmp_path / name
    mp.write_text(json.dumps(manifest), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-B",
            str(VERIFY_PY),
            str(mp),
            str(raw_dir),
            "--spec",
            str(SPEC),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_c01_valid_fixture_passes(tmp_path):
    m, raw = make_valid_fixture(tmp_path)
    r = run_cli(m, raw, tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    data = json.loads(r.stdout)
    assert data["ok"] is True and data["details"]["clauses_checked"] == 51


@pytest.mark.parametrize(
    "fault_id,expected_tag",
    [
        ("corrupted_sha", "corrupted_sha256"),
        ("nan_value", "missing_or_nan"),
        ("empty_lane", "empty_lane"),
        ("deleted_gate", "deleted_or_altered_gate_spec"),
        ("stale_binary", "stale_binary_sha"),
        ("zero_tests", "zero_tests_executed"),
        ("broken_pair", "broken_pair_or_censor_mix"),
        ("spoofed_eval", "spoofed_evaluator_digest"),
        ("unconverged_audit", "audit_unconverged"),
    ],
)
def test_c01_rejects_deliberate_faults(tmp_path, fault_id, expected_tag):
    m, raw = make_valid_fixture(tmp_path)
    m = copy.deepcopy(m)
    if fault_id == "corrupted_sha":
        (raw / "model.pt").write_bytes(b"tampered-weights")
    elif fault_id == "nan_value":
        m["gate_observations"]["clauses"]["G_PROD_02.plastic_ctm_us_per_tick_max"] = (
            float("nan")
        )
    elif fault_id == "empty_lane":
        lines = [
            json.loads(l)
            for l in (raw / "arena_pairs.jsonl").read_text().splitlines()
            if l.strip()
        ]
        kept = [r for r in lines if r["lane"] != "go9_cn"]
        (raw / "arena_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in kept) + "\n"
        )
        m["file_hashes"]["arena_pairs.jsonl"] = sha(raw / "arena_pairs.jsonl")
    elif fault_id == "deleted_gate":
        del m["gate_observations"]["clauses"][
            "G_PROD_06.rapfi_freestyle_and_fair_score_min"
        ]
    elif fault_id == "stale_binary":
        m["arena_receipt"]["binary_sha256"] = "0" * 64
    elif fault_id == "zero_tests":
        m["test_receipt"]["suites"]["rust_origin174"]["passed"] = 0
    elif fault_id == "broken_pair":
        lines = [
            json.loads(l)
            for l in (raw / "arena_pairs.jsonl").read_text().splitlines()
            if l.strip()
        ]
        lines.pop()  # drop one color-swapped leg
        (raw / "arena_pairs.jsonl").write_text(
            "\n".join(json.dumps(r) for r in lines) + "\n"
        )
        m["file_hashes"]["arena_pairs.jsonl"] = sha(raw / "arena_pairs.jsonl")
    elif fault_id == "spoofed_eval":
        m["arena_receipt"]["evaluators"]["suite_primary"]["arm_b_loaded_sha256"] = (
            "f" * 64
        )
    elif fault_id == "unconverged_audit":
        m["audit_receipt"]["p1_unresolved"] = 1

    r = run_cli(m, raw, tmp_path, f"manifest_{fault_id}.json")
    assert r.returncode != 0, f"Fault {fault_id} unexpectedly passed!"
    data = json.loads(r.stdout)
    assert any(expected_tag in e for e in data["errors"]), (
        f"Expected {expected_tag} in {data['errors']}"
    )


def test_c01_preserves_origin173_p0_01_red_reproduction():
    """Preserved baseline red test: Origin173 binary must still fail probe_server.py with rc=1."""
    if not Q173_BIN.is_file():
        pytest.skip("Origin173 historical binary absent on this host")
    r = subprocess.run(
        [sys.executable, "-B", str(PROBE_PY), str(Q173_BIN), "--repeat", "5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1, (
        f"Expected Origin173 red failure, got rc={r.returncode}: {r.stdout}"
    )
    assert "space-before-colon" in r.stdout and "'0': 5" in r.stdout
