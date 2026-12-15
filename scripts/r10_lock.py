#!/usr/bin/env python3
"""R10: freeze the theory. Clones the evidence branch from the remote into a new directory, checks
every R01-R09 artifact against its node manifest, re-runs the deterministic R03/R04/R06/R07/R09
scripts from the clone and compares their outputs byte for byte, then writes theory.lock.json with
the frozen statistical plan and the gate feasibility numbers.

Usage: r10_lock.py OUT.json VENV_PYTHON
"""
import hashlib
import json
import math
import shutil
import subprocess as sp
import sys
import tempfile
from pathlib import Path

REMOTE = "https://github.com/cosmosapjw-quantum/quartz.git"
BRANCH = "evidence/quartz-v1.2-convergence-20261215"
NODES = ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def binom_ge2(n, p):
    return 1 - (1 - p) ** n - n * p * (1 - p) ** (n - 1)


def main():
    out_path, venv_py = Path(sys.argv[1]), sys.argv[2]
    tmp = Path(tempfile.mkdtemp(prefix="v12conv_r10_"))
    clone = tmp / "evidence"
    sp.run(["git", "clone", "-q", "--single-branch", "--branch", BRANCH, REMOTE, str(clone)], check=True)
    head = sp.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    base = clone / "runs/v12conv/attempt-1"
    artifacts, manifest_ok = {}, {}
    for node in NODES:
        nd = base / node
        man = nd / "raw_manifest.sha256"
        ok = True
        for line in man.read_text().splitlines():
            h, name = line.split(maxsplit=1)
            name = name.strip().lstrip("*")
            f = nd / Path(name).name
            if not f.exists() or sha(f) != h:
                ok = False
        manifest_ok[node] = ok
        artifacts[node] = {f.name: sha(f) for f in sorted(nd.iterdir()) if f.is_file()}
    # re-run deterministic scripts from the clone, outputs into the temp dir
    work = tmp / "rerun"
    shutil.copytree(base, work / "attempt-1")
    scripts = clone / "scripts"
    reruns = {}

    def rerun(name, cmd, produced, committed):
        r = sp.run(cmd, cwd=work, capture_output=True, text=True)
        same = r.returncode == 0 and sha(produced) == sha(committed)
        reruns[name] = {"rc": r.returncode, "identical": same, "sha_rerun": sha(produced) if Path(produced).exists() else None,
                        "sha_committed": sha(committed)}

    rerun("r03_numbers", ["python3", str(scripts / "r03_numbers.py"), str(work / "r03.json")], work / "r03.json", base / "R03/r03_numbers.json")
    rerun("r06_sim", [venv_py, "-I", str(scripts / "r06_sim.py"), str(work / "r06.json")], work / "r06.json", base / "R06/counterexamples.json")
    rerun("r07_pilot", ["python3", str(scripts / "r07_pilot.py"), str(work / "r07.json"), str(base / "R06/counterexamples.json")], work / "r07.json", base / "R07/pilot.json")
    r04dir = work / "r04"
    r04dir.mkdir()
    shutil.copy(base / "R04/candidate_spec.json", r04dir)
    rerun("r04_candidates", ["python3", str(scripts / "r04_candidates.py"), str(r04dir)], r04dir / "candidates.jsonl", base / "R04/candidates.jsonl")
    r = sp.run(["python3", str(scripts / "r09_check.py"), str(work / "attempt-1")], capture_output=True, text=True)
    reruns["r09_check"] = {"rc": r.returncode, "identical": r.returncode == 0 and json.loads(r.stdout)["problems"] == []}
    feas = {
        "c04_serial_queries_per_lane": 24,
        "p_lane_two_or_more_exceedances": {str(p): binom_ge2(24, p) for p in (0.005, 0.01, 0.02, 0.05)},
        "p_no_block0_overrun_in_2000_queries": {str(a): (1 - a) ** 2000 for a in (1e-5, 1e-4, 1e-3)},
        "conclusion": "a per-lane p95 over 24 queries fails once two requests exceed 8 ms; per-request exceedance must be about 0.01 or lower, and the first-stage risk about 1e-4 or lower, for the C04 gate to pass with high probability"}
    lock = {
        "schema": "quartz_v12conv_theory_lock/1", "node": "R10", "attempt": 1,
        "verified_in_fresh_clone": {"remote": REMOTE, "branch": BRANCH, "head": head, "manifests_match": manifest_ok, "reruns": reruns},
        "artifacts_sha256": artifacts,
        "frozen": {
            "risk_budgets": {"P_compat": {"alpha_request": 0.01, "alpha_first_stage": 0.0001, "alpha_terminal": 0.0009, "A_ledger": 0.009},
                             "P8": {"alpha_request": 0.02, "alpha_first_stage": 0.0001, "alpha_terminal": 0.0049, "A_ledger": 0.015},
                             "derivation": "gate_feasibility below; constants are global, identical for every game (no per-game tuning)"},
            "gate_feasibility": feas,
            "selection": "R08 claims.json (selected, deferred, shadow, withdrawn) and the four M03 ablation arms",
            "statistical_plan": {
                "O1_cost": "R01 unchanged",
                "O2_identity": "R01 unchanged; visit_probs required on both sides; missing field = failure",
                "O3_search_gate": "spec G_PROD_04 operators unchanged, P_compat, low band; the C04 harness of v1.1.0 with the RC binary",
                "O4_rtt_target": "R01 unchanged: upper end of the paired-block bootstrap 95% interval of the worst-lane client RTT p95 <= 8.000 ms on P8, low band; timeouts count as exceedances; one look",
                "O5_direct_strength": "R03 amendment: 9 lanes x 192 openings x 2 colours = 3,456 games; one-sided 95% lower bound of the family-macro score >= 0.48; opening clusters; one look",
                "O6_training": "R01 unchanged (72 fits; precision rule)",
                "O7_spec_arena": "spec G_PROD_06 clauses as written",
                "repeated_looks": "none registered; a failed confirmatory test starts a new attempt with new seeds"},
            "independent_sets": {"latency_confirmatory_seeds": [2026121550, 2026121599], "arena_direct_seeds": [2026121600, 2026121649],
                                 "arena_suite_seeds": [2026121650, 2026121699], "training_seeds": [2026121700, 2026121799],
                                 "autosim_seeds": [2026121800, 2026121849], "rule": "diagnostic data (2026121500-549) never enter a confirmatory test"}},
        "change_rule": "any change to the files hashed above starts attempt 2 for the changed node and its descendants"}
    out_path.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"head": head, "manifests": manifest_ok, "reruns": {k: v["identical"] for k, v in reruns.items()}}, indent=1))
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
