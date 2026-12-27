#!/usr/bin/env python3
"""QUARTZ v1.3 F01 RC Freeze Manifest Sealer."""
from __future__ import annotations

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
ASSETS = Path.home() / "quantum/research/quartz_v110_release_20261215_run/assets"


def _sha(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> int:
    out_dir = RUN / "attempt-17/F01"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Enforce 100% clean tracked/untracked $SRC before sealing!
    dirty = sp.check_output(["git", "-C", str(SRC), "status", "--porcelain", "--untracked-files=all"], text=True).strip()
    assert not dirty, f"SRC is dirty before F01 freeze:\n{dirty}"
    rc_commit = sp.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
    rc_tree = sp.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD^{tree}"], text=True).strip()
    games_tree = sp.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD:src/games"], text=True).strip()
    assert games_tree == "36d090d84773438951f7cb7b832c2a0d17d426d8", games_tree
    rustc_vv = sp.check_output(["rustc", "-vV"], cwd=SRC, text=True).strip()
    bin_path = RUN / "bins/rc-v13"
    rc_bin_sha = _sha(bin_path)
    rb_rep = json.loads(Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/tmp/c06_rebuild/report.json").read_text())
    assert rb_rep["bit_identical"] is True and rb_rep["sha256_a"] == rc_bin_sha and rb_rep["commit"] == rc_commit

    c08 = json.loads((RUN / "attempt-12/C08/pilot.json").read_text())
    assert _sha(Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/raw") / c08["opening_bank_filename"]) == c08["opening_bank_sha256"]
    l02 = json.loads((RUN / "attempt-4/L02/architectures.json").read_text())
    models = {p.name: _sha(p) for p in sorted((ASSETS / "models").glob("*.pt"))}
    observers = {p.name: _sha(p) for p in sorted((ASSETS / "observers").glob("*.bin"))}
    assert len(models) == 2 and len(observers) == 7

    # Seal B_per_stratum from C08 (allow override via env only BEFORE running F01 if pre-decided)
    B_per_stratum = int(c08["B_per_stratum_recommended"])
    scripts_sha = {p.name: _sha(p) for p in sorted((SRC / "tools/v13").glob("*.py"))}

    freeze = {
        "schema": "quartz_v13_f01_freeze/1",
        "node": "F01",
        "attempt": 17,
        "version": "1.3.0",
        "api_version": "1.1",
        "rc_commit": rc_commit,
        "rc_tree": rc_tree,
        "games_tree": games_tree,
        "games_frozen_commit": "aa2e1332ad672907ab765244f3516be2a561b5a1",
        "cargo_lock_sha256": _sha(SRC / "Cargo.lock"),
        "spec_sha256": _sha(SRC / "docs/production/PRODUCTION_GATES_SPEC.json"),
        "rustc_vv": rustc_vv,
        "rc_binary_sha256": rc_bin_sha,
        "models": models,
        "observers": observers,
        "opening_bank_sha256": c08["opening_bank_sha256"],
        "opening_bank_filename": c08["opening_bank_filename"],
        "shared_load_k_burst": c08["k_burst_frozen"],
        "worker_cpu_cores": c08["worker_cpu_cores"],
        "arena_cpu_cores": c08["arena_cpu_cores"],
        "shared_load_gpu_core": c08.get("shared_load_gpu_core", 9),
        "shared_load_cpu_cores": [10, 11],
        "R_blk": c08["R_blk_selected"],
        "B_per_stratum": B_per_stratum,
        "M_per_1round_block": c08["M_per_1round_block"],
        "confirmation_k": 10,
        "alpha_k10_p8": round(0.05 / 110.0, 10),
        "learning_confirmation_k": 10,
        "alpha_k1_learning_per_claim": round(0.025 / 110.0, 10),
        "frozen_learning_G": l02["selected_for_f01_confirm"]["generator_G"],
        "frozen_learning_H1": l02["selected_for_f01_confirm"]["candidate_H1"],
        "frozen_learning_H0": l02["selected_for_f01_confirm"]["baseline_H0"],
        "learning_confirmatory_panels": 4,
        "analysis_scripts_sha256": scripts_sha,
    }
    freeze_p = out_dir / "freeze.json"
    freeze_p.write_text(json.dumps(freeze, indent=2, sort_keys=True) + "\n")
    f_sha = _sha(freeze_p)
    (out_dir / "commands.jsonl").write_text(json.dumps({"label": "f01_freeze", "argv": ["python", "tools/v13/f01_freeze.py"], "rc": 0}) + "\n")
    (out_dir / "drift.md").write_text(
        f"# F01 Drift Audit\n\n"
        f"- Sealed single RC commit `{rc_commit}` and bit-identical binary `{rc_bin_sha}`.\n"
        f"- Models (2), LOFGO observers (7), opening bank `{c08['opening_bank_filename']}` SHA `{c08['opening_bank_sha256'][:16]}...`, `k=10` (`1/alpha_10=2200`), `B_per_stratum={B_per_stratum}`, `k_burst={c08['k_burst_frozen']}`.\n"
        f"- Worker cores `{c08['worker_cpu_cores']}`, arena server cores `{c08['arena_cpu_cores']}`.\n"
        f"- No tracked source modifications permitted after F01.\n- Verdict: SEALED (`freeze.json` sha256=`{f_sha}`).\n"
    )
    (out_dir / "audit.json").write_text(json.dumps({"node": "F01", "attempt": 17, "status": "DONE", "p0_findings": 0, "p1_findings": 0, "rc_sha256": f_sha, "rc_commit": rc_commit}, indent=2) + "\n")
    print(json.dumps({"ok": True, "rc_commit": rc_commit, "rc_binary_sha256": rc_bin_sha, "rc_freeze_sha256": f_sha, "B_per_stratum": B_per_stratum}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
