"""Explicit checks shared by the A01 and P01 entry points, including python -O."""

import json
import math
import operator
from tools.v13.recovery import require, digest, SRC, PLAN

SPEC = SRC / "docs/production/PRODUCTION_GATES_SPEC.json"
ASSETS = {
    "quartz-release.tar.gz",
    "SBOM.json",
    "SHA256SUMS",
    "approval.json",
    "release-assets.sha256",
}


def shared_architecture(record, freeze):
    """Compare executed per-lane configurations, not a declared pass flag."""
    families = json.loads((PLAN / "DAG.json").read_text())["families"]
    lanes = {l for g in families.values() for l in g}
    require(
        record["rc_binary_sha256"] == freeze["rc_binary_sha256"], "architecture binary"
    )
    require(
        record["worker_sha256"] == digest(SRC / "tools/v13/worker_v13.py"),
        "architecture worker",
    )
    require(set(record["lanes"]) == lanes, "architecture coverage")
    hashes = set()
    for row in record["lanes"].values():
        require(row["optuna_trials"] == 0 and row["overrides"] == {}, "per-game tuning")
        require(
            row["controller"] == "quartz_prod"
            and row["observer_role"] == "feedback_only",
            "controller",
        )
        require(
            row["models"] == freeze["models"] and len(row["models"]) == 2,
            "model mismatch",
        )
        config = row["effective_config"]
        require(isinstance(config, dict) and config, "empty config")
        hashes.add(json.dumps(config, sort_keys=True, allow_nan=False))
    require(len(hashes) == 1, "architecture differs between lanes")
    return True


def approval_check(approval, restore, run, release, head):
    spec = json.loads(SPEC.read_text())
    require(
        approval["spec"]
        == digest(SPEC)
        == json.loads((PLAN / "DAG.json").read_text())["spec"],
        "spec",
    )
    require(
        approval["commit"] == restore["commit"] == head
        and approval["binary"] == restore["binary"] == digest(run / "bins/rc-v13"),
        "mixed RC",
    )
    require(
        approval["verdict"] == "PRODUCTION_RELEASE_APPROVED"
        and approval["P0"] == approval["P1"] == [],
        "hold",
    )
    require(
        restore["status"] == "RC_VERIFIED"
        and restore["rollback"] is True
        and restore["gpu"] is True,
        "restore",
    )
    require(
        approval["invariants"]
        == {
            k: {"condition": v, "verified": True} for k, v in spec["invariants"].items()
        }
        and all(x["verified"] is True for x in approval["invariants"].values()),
        "invariants",
    )
    rules = {
        f"{group}.{k}": v
        for group, g in spec["gates"].items()
        for k, v in g["clauses"].items()
    }
    require(
        set(approval["clauses"]) == rules.keys() and len(rules) == 51, "missing clause"
    )
    for key, rule in rules.items():
        r = approval["clauses"][key]
        value = r["measured"]
        require(
            rule == {k: v for k, v in r.items() if k not in ("measured", "sources")},
            key,
        )
        require(
            type(value) in (int, float, bool)
            and math.isfinite(value)
            and isinstance(value, bool) == isinstance(rule["value"], bool)
            and {"==": operator.eq, "<=": operator.le, ">=": operator.ge}[rule["op"]](
                value, rule["value"]
            ),
            key,
        )
        require(
            r["sources"]
            and all(
                (run / p).resolve().is_relative_to(run.resolve())
                and digest(run / p) == h
                for p, h in r["sources"].items()
            ),
            key,
        )
    mandatory = approval["v13_mandatory"]
    require(
        all(
            mandatory[k] is True
            for k in (
                "g01_joint_p8_pass",
                "d03_faults_all_ok",
                "c09_tamper_tests_passed",
            )
        )
        and mandatory["c09_P0"] == mandatory["c09_P1"] == [],
        "mandatory",
    )
    require(
        set(restore["assets"]) == ASSETS
        and all(digest(release / name) == h for name, h in restore["assets"].items()),
        "incomplete assets",
    )
    require(
        digest(release / "approval.json")
        == digest(run / "attempt-1/A01/approval.json"),
        "approval mismatch",
    )
    require(
        set(approval["artifacts"])
        == ASSETS - {"approval.json", "release-assets.sha256"}
        and all(restore["assets"][k] == h for k, h in approval["artifacts"].items()),
        "wrong package",
    )
    return True
