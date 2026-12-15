#!/usr/bin/env python3
"""C01: separate v1.1.0, C14R (path F) and the release candidate path S; reproduce the v1.1.0 binary
from S and the recorded CPU decision parity; parse the spec. Usage: c01_baseline.py NODE_DIR"""
import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

HOME = Path.home()
S = HOME / "quantum/research/quartz_v12_convergence_20261215"
RUN = HOME / "quantum/research/quartz_v12_convergence_20261215_run"
R = HOME / "quantum/research/quartz_v110_release_20261215_run"
FROZEN = "aa2e1332ad672907ab765244f3516be2a561b5a1"


def git(*a, cwd=S):
    return sp.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def version(bin_path):
    p = sp.run([str(bin_path), "--version"], capture_output=True, text=True)
    return p.stdout.strip() or p.stderr.strip()


def main():
    node = Path(sys.argv[1])
    spec_path = S / "docs/production/PRODUCTION_GATES_SPEC.json"
    spec = json.loads(spec_path.read_text())
    gates = {gid: {"title": g["title"], "clauses": g["clauses"]} for gid, g in spec["gates"].items()}
    n_clauses = sum(len(g["clauses"]) for g in gates.values())
    paths = {
        "v1.1.0": {"commit": git("rev-parse", "v1.1.0^{commit}"), "binary": R / "bins/mcts_demo_v110_e02c7736"},
        "S": {"commit": git("rev-parse", "HEAD"), "binary": RUN / "bins/mcts_demo_S_bfefd9b1"},
        "F_C14R": {"commit": "574ea5609386ee738832580b3cb0be3c6c4102de", "binary": R / "v12/bins/mcts_demo_574ea560_c14r"},
    }
    out_paths = {}
    for name, p in paths.items():
        files = git("diff", "--name-only", FROZEN, p["commit"], "--", "src/games").splitlines()
        out_paths[name] = {
            "commit": p["commit"],
            "tree": git("rev-parse", f"{p['commit']}^{{tree}}"),
            "binary_path": str(p["binary"]).replace(str(HOME), "~"),
            "binary_sha256": sha(p["binary"]),
            "version_string": version(p["binary"]),
            "src_games_diff_vs_frozen": files,
            "eligible_for_S": not files,
        }
    s_vs_v110 = git("diff", "--name-only", paths["v1.1.0"]["commit"], paths["S"]["commit"]).splitlines()
    parity = json.loads((node / "decision_parity_reproduction.json").read_text())
    lanes = parity.get("lanes", {})
    mism = {ln: len(v.get("mismatches", [])) for ln, v in lanes.items()}
    reqs = {ln: v.get("requests") for ln, v in lanes.items()}
    inv = json.loads((RUN / "attempt-1/N00/inventory.json").read_text())
    out = {
        "schema": "quartz_v12conv_baseline/1", "node": "C01",
        "paths": out_paths,
        "S_minus_v110_files": s_vs_v110,
        "S_source_equals_v110_outside_docs": all(f.startswith("docs/") for f in s_vs_v110),
        "rebuild_reproduction": {"S_rebuild_sha256": out_paths["S"]["binary_sha256"],
                                 "v110_published_sha256": out_paths["v1.1.0"]["binary_sha256"],
                                 "bit_identical": out_paths["S"]["binary_sha256"] == out_paths["v1.1.0"]["binary_sha256"],
                                 "build": "tools/release/build_release.sh with the shared research target, rustc 1.100.1"},
        "decision_parity_reproduction": {"binaries": {k: v.get("sha256") for k, v in parity.get("binaries", {}).items()},
                                         "requests_per_lane": reqs, "requests_total": sum(x or 0 for x in reqs.values()),
                                         "mismatches_per_lane": mism, "mismatches_total": sum(mism.values()),
                                         "recorded_earlier": "decision_parity_cpu_rc2.json (v1.1.0 release evidence): 0 mismatches; opt history c14r_vs_v110 accepted on the CPU path"},
        "identity_rule": "the version string is the same (crate 1.1.0) for v1.1.0, S and C14R; binaries are identified by SHA-256 only",
        "spec": {"path": "docs/production/PRODUCTION_GATES_SPEC.json", "sha256": sha(spec_path),
                 "invariants": spec["invariants"], "gates": gates, "n_gates": len(gates), "n_clauses": n_clauses,
                 "policy": spec.get("policy")},
        "models_and_observers": {"models": inv.get("models"), "observers": inv.get("observers")},
        "decision": "S (source identical to v1.1.0 outside docs, src/games equal to the frozen commit) is the release path; C14R keeps its three src/games changes and stays a research comparator outside S",
    }
    (node / "baseline.json").write_text(json.dumps(out, indent=1, sort_keys=True).replace(str(HOME), "~") + "\n")
    print(json.dumps({"bit_identical": out["rebuild_reproduction"]["bit_identical"], "mismatches_total": out["decision_parity_reproduction"]["mismatches_total"],
                      "requests_total": out["decision_parity_reproduction"]["requests_total"], "gates": len(gates), "clauses": n_clauses,
                      "invariants": len(spec["invariants"]), "eligible": {k: v["eligible_for_S"] for k, v in out_paths.items()},
                      "versions": {k: v["version_string"] for k, v in out_paths.items()}}, indent=1))


if __name__ == "__main__":
    main()
