"""Read-only predecessor, ancestry, assets, fit-provenance and CI survey."""

from pathlib import Path
import base64
import datetime
import hashlib
import json
import os
import stat
import subprocess
import zlib

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin154_cpu_memory_20261205")
D = ROOT / "docs/research/quartz_origin154_cpu_memory_20261205"
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
BASE = "25db97642444e38c74facf7eca6fa0ad120a681f"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def command(argv):
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=60)
    return {
        "argv": argv,
        "exit_code": p.returncode,
        "stdout": p.stdout,
        "stderr": p.stderr,
    }


def git(*argv):
    r = command(["git", *argv])
    assert r["exit_code"] == 0, r
    return r["stdout"].strip()


out = {
    "schema": "origin155_readonly_survey/v1",
    "observed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "source_root": str(ROOT),
    "source_run": str(RUN),
    "head": git("rev-parse", "HEAD"),
    "tree": git("rev-parse", "HEAD^{tree}"),
    "worktree_status": git("status", "--porcelain"),
    "remote": git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin154-cpu-memory-20261205",
    ),
    "new_games": 0,
    "new_inferences": 0,
    "new_searches": 0,
    "source_mutations": False,
    "runtime_probe_executions": 0,
}
assert out["head"] == BASE and not out["worktree_status"]
assert out["remote"].split()[0] == BASE
anchors = json.loads((D / "DRIFT154.jsonl").read_text().splitlines()[-1])["anchors"]
out["anchors"] = []
for a in anchors:
    b = subprocess.check_output(
        ["git", "show", a["commit"] + ":" + a["path"]], cwd=ROOT
    )
    digest = hashlib.sha256(b).hexdigest()
    assert digest == a["sha256"]
    out["anchors"].append(dict(a, bytes=len(b), contents=b.decode()))
names = (
    "RESURRECTION154.json",
    "MATHHARNESS154.json",
    "MUTATION_CLOSE154.json",
    "DRIFT_SEMANTICS154.md",
    "ENGINE_ROUTES154.json",
    "ASSET_BACKUP154.json",
    "MOHEX_REPAIR154.json",
    "EXTERNAL_RESULTS154.json",
    "RESULTS154.json",
    "EVIDENCE_REVIEW154.json",
    "PLAN154.json",
    "NEXT154.md",
    "external154.py",
    "asset_snapshot154.py",
    "research154.py",
    "THEORY_FREEZE154.json",
)
out["documents"] = {
    n: {"path": str(D / n), "sha256": sha(D / n), "bytes": (D / n).stat().st_size}
    for n in names
}
registry = read(D / "RESURRECTION154.json")
h = read(D / "MATHHARNESS154.json")
assert registry["record_count"] == len(registry["records"]) == 1031
assert len(h["candidates"]) == 20
out["genealogy"] = {
    "historical_context_records": registry["record_count"],
    "new154_candidates": len(h["candidates"]),
    "prospective155_context_records": registry["record_count"] + len(h["candidates"]),
    "identity_policy": registry["identity_policy"],
    "all_whole_candidates_rerun": False,
    "reuse_route_catalog": registry["reused_route_catalog"],
    "latest_candidates": h["candidates"],
    "parent_empirical_events": {
        k: {q: v[q] for q in ("candidate", "score", "context", "scope")}
        for k, v in h["evidence"].items()
        if v["kind"] == "empirical"
    },
    "parent_components": len(h["components"]),
}
routes = read(D / "ENGINE_ROUTES154.json")
assets = read(D / "ASSET_BACKUP154.json")
registry_checks = {}
for name, row in routes["assets"].items():
    p = Path(row["path"])
    r = dict(path=str(p), exists=p.is_file(), symlink=p.is_symlink())
    if p.is_file():
        r.update(
            sha256=sha(p), bytes=p.stat().st_size, executable=os.access(p, os.X_OK)
        )
        assert r["sha256"] == row["sha256"], (name, r)
    registry_checks[name] = r
out["named_asset_checks"] = registry_checks
snap_checks = []
for digest, row in assets["objects"].items():
    p = RUN / row["relative_to_run"]
    assert (
        p.is_file()
        and not p.is_symlink()
        and sha(p) == digest
        and p.stat().st_size == row["bytes"]
    )
    snap_checks.append(
        {
            "sha256": digest,
            "relative_path": row["relative_to_run"],
            "bytes": row["bytes"],
        }
    )
runtime_checks = {}
for name, row in assets["runtime"].items():
    p = RUN / "external_assets/runtime" / row["relative_to_runtime"]
    source = assets["source_to_snapshot"][row["source_path"]]
    assert p.is_file() and not p.is_symlink() and sha(p) == source["sha256"]
    assert p.stat().st_size == source["bytes"]
    runtime_checks[name] = {
        "relative_path": str(p.relative_to(RUN)),
        "sha256": source["sha256"],
        "bytes": p.stat().st_size,
        "mode": stat.S_IMODE(p.stat().st_mode),
    }
out["asset_snapshot_checks"] = snap_checks
out["runtime_checks"] = runtime_checks
out["asset_totals"] = assets["totals"]
out["routes"] = [
    {k: row[k] for k in ("route", "lanes", "search", "input_names")}
    for row in routes["routes"]
]
out["blocked_rules"] = routes["blocked_rule_routes"]
out["route_aliases"] = routes["aliases"]
out["path_lookup"] = routes["path_lookup"]
out["mohex_repair"] = read(D / "MOHEX_REPAIR154.json")
out["external_parent"] = {
    n: {"path": str(RUN / "external154" / n), "sha256": sha(RUN / "external154" / n)}
    for n in ("PLAN.json", "SPEC.json", "SUMMARY.json", "AUDIT154.json")
}
ep = read(RUN / "external154/PLAN.json")
out["external_parent_plan"] = {
    "planned_games": ep["planned_games"],
    "cells": ep["cells"],
    "openings": ep["openings"],
    "opening_evidence": ep["opening_evidence"],
}
out["model_candidates"] = {}
for lane in read(D / "PLAN154.json")["lanes"]:
    rows = {}
    for label in ("F", "D"):
        p = RUN / "learning154/models" / lane / "1545101" / (label + ".bin")
        f = p.with_suffix(".fit.json")
        fit = read(f)
        assert (
            fit["status"] == "completed"
            and fit["updates"] == 48
            and fit["final_sha256"] == sha(p)
        )
        assert fit["initial_sha256"] == sha(p.parent / "init.bin")
        assert fit["teacher_sha256"] == sha(
            RUN / "learning154/teachers" / (lane + ".json")
        )
        assert fit["plan_sha256"] == sha(D / "PLAN154.json")
        rows[label] = {
            "path": str(p),
            "sha256": sha(p),
            "bytes": p.stat().st_size,
            "fit_receipt_path": str(f),
            "fit_receipt_sha256": sha(f),
            "updates": 48,
            "initial_path": str(p.parent / "init.bin"),
            "initial_sha256": fit["initial_sha256"],
            "teacher_path": str(RUN / "learning154/teachers" / (lane + ".json")),
            "teacher_sha256": fit["teacher_sha256"],
            "source_plan_sha256": fit["plan_sha256"],
            "new155_training_credit": False,
        }
    assert rows["F"]["sha256"] != rows["D"]["sha256"], ("epoch alias", lane)
    out["model_candidates"][lane] = rows
out["panel154"] = {
    "path": str(RUN / "learning154/PANEL154.json"),
    "sha256": sha(RUN / "learning154/PANEL154.json"),
    "root_exclusion_scope": "all154 splits plus retained parent153/native152 keys; new155 generator must bind exact exclusions",
}
out["ci"] = command(
    [
        "gh",
        "run",
        "view",
        "47441907255",
        "--json",
        "databaseId,headSha,status,conclusion,jobs,url",
    ]
)
out["ci_failed_logs"] = command(["gh", "run", "view", "47441907255", "--log-failed"])
out["source_worktree_clean_after"] = not git("status", "--porcelain")
assert out["source_worktree_clean_after"]
raw = (json.dumps(out, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
print(
    "PACK155 "
    + json.dumps(
        {
            "b64": base64.b64encode(zlib.compress(raw, 9)).decode(),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
        }
    ),
    flush=True,
)
