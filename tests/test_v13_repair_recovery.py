"""Recovery tests have no network, publication, game or GPU side effects."""

import json
import subprocess
import sys

import numpy as np
import pytest

from tools.v13 import joint_power as jp, recovery as rec
from tools.v13 import release_contract as rc


def test_dag_and_repair():
    g = rec.load_plan()
    assert len(g) == 54 and {"B09", "F01", "C08", "A01", "P01", "P02"} <= rec.affected(
        g, ["B04"]
    )
    assert "B00" not in rec.affected(g, ["C08"])
    assert set(g["C08"]["parents"]) >= {"B09"}


def test_receipt_recompute_and_invalidate(tmp_path):
    g = rec.load_plan()
    d = tmp_path / "attempt-1/B00"
    d.mkdir(parents=True)
    head = "a" * 40
    ledger = tmp_path / "journal.jsonl"
    row = dict(
        id="B00",
        state="DONE",
        source=head,
        evidence="b" * 40,
        backup="c" * 64,
        dag=rec.PIN,
        attempt=1,
        prev="0" * 64,
        parents={},
    )
    for name in ["commands.jsonl", "drift.md", "restore_baseline.json"]:
        (d / name).write_text("ok")
    (d / "node_review.json").write_text(
        json.dumps(
            dict(
                node="B00",
                source=head,
                P0=[],
                P1=[],
                independent_check=True,
                result="VERIFIED",
                command_evidence="commands.jsonl",
            )
        )
    )
    row["files"] = {p.name: rec.digest(p) for p in d.iterdir()}
    (d / "witness.json").write_text(json.dumps(dict(verified=True, **row)))
    row["witness"] = rec.digest(d / "witness.json")
    ledger.write_text(json.dumps(row) + "\n")
    active, tip = rec.replay(g, tmp_path, head, ledger)
    assert set(active) == {"B00"}
    cancel = dict(id="B00", state="INVALIDATE", dag=rec.PIN, prev=tip, reason="test")
    ledger.write_text(ledger.read_text() + json.dumps(cancel) + "\n")
    assert not rec.replay(g, tmp_path, head, ledger)[0]
    (d / "drift.md").write_text("changed")
    with pytest.raises(ValueError, match="evidence mismatch"):
        rec.replay(g, tmp_path, head, ledger)
    ledger.write_text("{}")
    with pytest.raises(ValueError, match="partial"):
        rec.replay(g, tmp_path, head, ledger)


@pytest.mark.parametrize("opt", [[], ["-O"]])
def test_unapproved_entries_make_no_calls(opt):
    code = """
import importlib,subprocess,tempfile
from pathlib import Path
from tools.v13 import recovery as r
mods=[importlib.import_module("tools.v13."+name) for name in ["c08_pilot","f01_freeze","a01_audit","p01_publish"]]
def forbidden(*a,**kw): raise AssertionError("unexpected process")
with tempfile.TemporaryDirectory() as tmp:
    r.git=lambda *a:"a"*40
    orig=r.state
    r.state=lambda run:orig(Path(tmp))
    subprocess.run=subprocess.Popen=subprocess.check_output=forbidden
    for m in mods:
        m.RUN=Path(tmp)
        try:
            m.main()
        except (ValueError,RuntimeError) as e:
            if not any(x in str(e) for x in ["HOLD","optimized","assertions"]): raise
        else: raise AssertionError("admitted "+m.__name__)
    if list(Path(tmp).iterdir()): raise AssertionError("partial writes")
"""
    subprocess.run([sys.executable, "-B", *opt, "-c", code], cwd=rec.SRC, check=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("overrides", {"coef": 1}),
        ("optuna_trials", 1),
        ("effective_config", {"temp": 1}),
        ("controller", "learned"),
        ("observer_role", "action"),
    ],
)
def test_architecture(field, value):
    freeze = dict(rc_binary_sha256="1" * 64, models={"a": "2" * 64, "b": "3" * 64})
    row = dict(
        controller="quartz_prod",
        observer_role="feedback_only",
        models=freeze["models"],
        effective_config={"temp": 0.9},
        optuna_trials=0,
        overrides={},
    )
    record = dict(
        rc_binary_sha256=freeze["rc_binary_sha256"],
        worker_sha256=rec.digest(rec.SRC / "tools/v13/worker_v13.py"),
        lanes={l: dict(row) for l in jp.LANES},
    )
    assert rc.shared_architecture(record, freeze)
    record["lanes"]["chess"][field] = value
    with pytest.raises(ValueError):
        rc.shared_architecture(record, freeze)


def test_power_and_tail():
    v = jp.chess_bound(
        {
            "strata": {
                "Gen2-174_low": {
                    "lane_summary": {
                        "chess": {"M_cap": 680, "max_n": 126, "mean_n": 2569 / 32}
                    }
                }
            },
            "B_per_stratum_recommended": 1800,
            "confirmation_k": 9,
        }
    )
    assert 1.98e-27 < v["power_upper"] < 1.99e-27
    scores = np.ones((2, 20))
    n = np.full((2, 20, 9), 100)
    d = np.zeros_like(n)
    d[1, :, 0] = 6
    assert jp.trial_score(scores, n, d, np.full(9, 100), 0.01).tolist() == [True, False]
    d[1, :, 0] = 0
    scores[1, :] = 0.4
    assert jp.trial_score(scores, n, d, np.full(9, 100), 0.01).tolist() == [True, False]


def test_bad_design_before_exposure():
    c = dict(
        k=12,
        blocks_per_stratum=[192],
        fatal_per_request=[1e-9, 1e-7],
        resample_lengths=[1, 3],
        available_hours=10,
        seed=10,
        replications=10000,
        hazard_basis_sha256="a" * 64,
        inference_rounds_per_block=1,
    )
    assert jp.validate_design(c, 12)
    for key, v in [
        ("k", 11),
        ("resample_lengths", [1, 5]),
        ("fatal_per_request", [0, 0.1]),
        ("inference_rounds_per_block", True),
        ("available_hours", float("nan")),
        ("seed", -1),
    ]:
        with pytest.raises(ValueError):
            jp.validate_design({**c, key: v}, 12)


def test_typed_approval_and_release_assets(tmp_path):
    spec = json.loads(rc.SPEC.read_text())
    run = tmp_path / "run"
    rel = tmp_path / "assets"
    rel.mkdir()
    src = run / "attempt-1/A01"
    src.mkdir(parents=True)
    (run / "bins").mkdir()
    binpath = run / "bins/rc-v13"
    binpath.write_bytes(b"test program")
    h = rec.digest(binpath)
    for name in rc.ASSETS:
        (rel / name).write_bytes(name.encode())
    head = "1" * 40
    a = dict(
        spec=rec.digest(rc.SPEC),
        commit=head,
        binary=h,
        verdict="PRODUCTION_RELEASE_APPROVED",
        P0=[],
        P1=[],
        invariants={
            k: dict(condition=v, verified=True) for k, v in spec["invariants"].items()
        },
        clauses={
            f"{g}.{k}": dict(**rule, measured=rule["value"], sources={"bins/rc-v13": h})
            for g, group in spec["gates"].items()
            for k, rule in group["clauses"].items()
        },
        v13_mandatory=dict(
            g01_joint_p8_pass=True,
            d03_faults_all_ok=True,
            c09_tamper_tests_passed=True,
            c09_P0=[],
            c09_P1=[],
        ),
        artifacts={
            k: rec.digest(rel / k)
            for k in rc.ASSETS - {"approval.json", "release-assets.sha256"}
        },
    )
    (rel / "approval.json").write_text(json.dumps(a))
    (src / "approval.json").write_text(json.dumps(a))
    restore = dict(
        commit=head,
        binary=h,
        status="RC_VERIFIED",
        gpu=True,
        rollback=True,
        assets={k: rec.digest(rel / k) for k in rc.ASSETS},
    )
    assert rc.approval_check(a, restore, run, rel, head)
    a["v13_mandatory"]["c09_tamper_tests_passed"] = 8
    with pytest.raises(ValueError):
        rc.approval_check(a, restore, run, rel, head)
    a["v13_mandatory"]["c09_tamper_tests_passed"] = True
    a["clauses"].popitem()
    with pytest.raises(ValueError):
        rc.approval_check(a, restore, run, rel, head)
