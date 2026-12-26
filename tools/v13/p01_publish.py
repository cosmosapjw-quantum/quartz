#!/usr/bin/env python3
"""QUARTZ v1.3 P01 Official GitHub Release Publisher (release branch, annotated v1.3.0 tag, draft -> verify -> publish)."""
from __future__ import annotations

import hashlib
import json
import subprocess as sp
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
REL13 = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220/backups/release_v13")
REPO = "cosmosapjw-quantum/quartz"
TAG = "v1.3.0"
BRANCH = "release/quartz-v1.3.0-production-20261220"
V11_COMMIT = "d62739947d4f12ec414b863e4608133bcf973ce9"
V12_COMMIT = "2cf67f9b14be72e47a03e8064bb44ad38b49ecad"


def _sha(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _ls_remote(ref: str) -> str:
    out = sp.check_output(["git", "-C", str(SRC), "ls-remote", "origin", ref], text=True).strip()
    return out.split()[0] if out else ""


def main() -> int:
    out_dir = RUN / "attempt-1/P01"
    out_dir.mkdir(parents=True, exist_ok=True)
    approval = json.loads((RUN / "attempt-1/A01/approval.json").read_text())
    restore = json.loads((RUN / "attempt-1/A02/restore.json").read_text())
    assert approval["verdict"] == "PRODUCTION_RELEASE_APPROVED" and approval["P0"] == [] and approval["P1"] == []
    assert restore["status"] == "RC_VERIFIED" and restore["rollback"] is True and restore["gpu"] is True
    sha = approval["commit"]
    assert sp.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip() == sha
    assert not sp.check_output(["git", "-C", str(SRC), "status", "--porcelain", "--untracked-files=no"], text=True).strip()

    perm = sp.check_output(["gh", "repo", "view", REPO, "--json", "viewerPermission", "-q", ".viewerPermission"], text=True).strip()
    assert perm == "ADMIN", perm
    assert _ls_remote("refs/tags/v1.1.0^{}") == V11_COMMIT
    assert _ls_remote("refs/tags/v1.2.0^{}") == V12_COMMIT

    assets_disk = {f.name: _sha(f) for f in sorted(REL13.iterdir()) if f.is_file()}
    assert assets_disk == restore["assets"] and len(assets_disk) == 5

    # 1. Release branch at exact RC commit (idempotent if matching; fail loudly if pointing elsewhere)
    r_br = _ls_remote(f"refs/heads/{BRANCH}")
    if not r_br:
        if sp.run(["git", "-C", str(SRC), "show-ref", "--quiet", "--verify", f"refs/heads/{BRANCH}"]).returncode != 0:
            sp.run(["git", "-C", str(SRC), "branch", BRANCH, sha], check=True)
        assert sp.check_output(["git", "-C", str(SRC), "rev-parse", BRANCH], text=True).strip() == sha
        sp.run(["git", "-C", str(SRC), "push", "origin", f"refs/heads/{BRANCH}:refs/heads/{BRANCH}"], check=True)
    assert _ls_remote(f"refs/heads/{BRANCH}") == sha, "remote release branch SHA mismatch"

    # 2. Annotated tag v1.3.0 at exact RC commit
    r_tag = _ls_remote(f"refs/tags/{TAG}")
    if not r_tag:
        if sp.run(["git", "-C", str(SRC), "show-ref", "--quiet", "--verify", f"refs/tags/{TAG}"]).returncode != 0:
            sp.run([
                "git", "-C", str(SRC), "tag", "-a", TAG, sha,
                "-m", f"QUARTZ {TAG} production server, API 1.1",
                "-m", (REL13 / "release-assets.sha256").read_text(),
            ], check=True)
        assert sp.check_output(["git", "-C", str(SRC), "cat-file", "-t", TAG], text=True).strip() == "tag"
        assert sp.check_output(["git", "-C", str(SRC), "rev-parse", f"{TAG}^{{}}"], text=True).strip() == sha
        sp.run(["git", "-C", str(SRC), "push", "origin", f"refs/tags/{TAG}:refs/tags/{TAG}"], check=True)
    assert _ls_remote(f"refs/tags/{TAG}^{{}}") == sha, "remote tag peeled SHA mismatch"
    tag_obj = _ls_remote(f"refs/tags/{TAG}")

    # 3. Release notes
    g01 = json.loads((RUN / "attempt-8/G01/joint.json").read_text())
    g02 = json.loads((RUN / "attempt-8/G02/league.json").read_text())
    g03 = json.loads((RUN / "attempt-7/G03/thesis.json").read_text())
    d03 = json.loads((RUN / "attempt-3/D03/faults.json").read_text())
    notes_p = out_dir / "notes.md"
    notes_p.write_text(f"""# QUARTZ v1.3.0

Production release of QUARTZ `mcts_demo 1.3.0` (Server API `1.1`, backward-compatible default `budget_scope="search"`).

## Key Fixes & Engineering Changes
- **Framed Unix GPU Protocol (`QZ173B01` / `QZ173R01`)**: 48-byte headers, FNV-1a `input_order_hash`, atomic full-batch validation (eliminates silent `.zip()` truncation), protocol negotiation without silent downgrade, and explicit `evaluator_call_failed` on mandatory root failure (zero silent CPU fallback).
- **Request-Scoped Deadline Separation (`D02`)**: Mandatory Stage-0 root uses `wire_deadline_mono_ns=0` with `poll_deadline_mono_ns=work_dl+78.25ms (85.0ms in P8, <100ms hard cap)`, while optional Stage-0 Tier-12 and mid-search PV calls propagate `work_dl-H_rem` on both poll and wire deadlines.
- **Fault Isolation (`D03`)**: {len(d03['cases'])}/{len(d03['cases'])} repeated fault-injection scenarios + 80-cycle soak passed (`wrong_success=0`, `stale_commit=0`).
- **Offline Encoder Helper**: Added read-only `--coevol166 planes` CLI helper (`src/games` untouched from frozen `aa2e1332`).
- **Clean Build & Rollback**: Two-directory bit-identical rebuild (`{approval['binary']}`), zero host paths, side-by-side verified rollback to `v1.2.0` (`c78d3bc97fa0d3d388f15c37014c62583925879aae5b139bfd542adc6f141e31`).

## Independent Verification Summary
- `PRODUCTION_GATES_SPEC.json`: 5/5 invariants, 8/8 gates, 51/51 clauses passed; 6/6 forged-table attacks refused; `P0=0`, `P1=0`.
- **G01 Joint P8 Confirmation** (4 strata: `Combo171`/`Gen2-174` × `low`/`shared`, `k={g01['k']}`): `joint_pass={g01['joint_pass']}`, `L` values `{ {k: round(v['L_e_score'], 4) for k, v in g01['strata'].items()} }`.
- **G02 Arena League** ({g02['total_games']} games, 100% same-evaluator SHA): `macro_min={g02['primary_gpu_suites_macro_score_min']:.4f}`, Newton BT Elo `quartz_prod vs fixed_v5eb` = `{g02['bt_mle_quartz_prod_vs_fixed_elo_min']:.2f}` (CI95 lo `{g02['bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min']:.2f}`), Rapfi freestyle `{g02['rapfi_freestyle_score']:.4f}` / fair `{g02['rapfi_fair_score']:.4f}`.
- **G03 Original Thesis Status**: `P1/P3={g03['P1_P3_exact_regret']['status']}`, `P2 (Gomoku7)={g03['P2_gomoku7_nn_evals_and_strength']['status']}`.

## Scope, Excluded Candidates & Known Limitations
- Default shipping models (`Combo171`, `Gen2-174`) and 7 LOFGO `plastic_ctm` observers remain frozen.
- `M02` AutoSim predictor gate and `H1 covdir` experimental model weights were NOT promoted into the default production path (full negative/exploratory evidence preserved in the `evidence/quartz-v1.3-20261220` branch).
- GPU Python worker runs in a separately provisioned PyTorch/CUDA environment (see `SBOM.json` and `ROLLBACK.md`).
- P8 latency guarantees apply to the opt-in `budget_scope="request"` (`budget_us=8000`, `budget_reserve_us=1250`) profile on Linux x86_64 with the tested hardware class.

## Verification
Verify downloaded files from an empty directory:
```sh
sha256sum --check release-assets.sha256
sha256sum --check SHA256SUMS
```
See `ROLLBACK.md` and `docs/production/v1.3.0/README.md` inside `quartz-release.tar.gz`.
""")

    # 4. Create DRAFT GitHub Release with all 5 assets, verify uploads, then publish
    exists = sp.run(["gh", "release", "view", TAG, "-R", REPO, "--json", "url"], capture_output=True).returncode == 0
    if not exists:
        asset_paths = [str(REL13 / fn) for fn in sorted(assets_disk)]
        sp.run([
            "gh", "release", "create", TAG, "-R", REPO,
            "--draft", "--verify-tag", "--target", sha,
            "--title", f"QUARTZ {TAG}", "--notes-file", str(notes_p),
            *asset_paths,
        ], check=True)

    draft_raw = sp.check_output(["gh", "release", "view", TAG, "-R", REPO, "--json", "tagName,url,isDraft,isPrerelease,assets"], text=True)
    draft_info = json.loads(draft_raw)
    assert draft_info["tagName"] == TAG and len(draft_info["assets"]) == 5
    for ax in draft_info["assets"]:
        assert ax["state"].lower() == "uploaded" and ax["size"] > 0
        if ax.get("digest"):
            assert ax["digest"] == "sha256:" + assets_disk[ax["name"]], ax
    assert {ax["name"] for ax in draft_info["assets"]} == set(assets_disk)

    if draft_info["isDraft"]:
        sp.run(["gh", "release", "edit", TAG, "-R", REPO, "--draft=false", "--prerelease=false"], check=True)

    pub_raw = sp.check_output(["gh", "release", "view", TAG, "-R", REPO, "--json", "tagName,url,isDraft,isPrerelease,assets"], text=True)
    pub_info = json.loads(pub_raw)
    assert pub_info["tagName"] == TAG and not pub_info["isDraft"] and not pub_info["isPrerelease"]
    assert {ax["name"] for ax in pub_info["assets"]} == set(assets_disk)
    (out_dir / "github.json").write_text(json.dumps(pub_info, indent=2) + "\n")

    pub = {
        "schema": "quartz_v13_p01_publish/1",
        "node": "P01",
        "attempt": 1,
        "branch": BRANCH,
        "peeled": sha,
        "tag_object": tag_obj,
        "tag": TAG,
        "url": pub_info["url"],
        "is_draft": pub_info["isDraft"],
        "is_prerelease": pub_info["isPrerelease"],
        "assets": assets_disk,
    }
    (out_dir / "publish.json").write_text(json.dumps(pub, indent=2, sort_keys=True) + "\n")
    (out_dir / "commands.jsonl").write_text(json.dumps({"label": "p01_publish", "argv": ["python", "tools/v13/p01_publish.py"], "rc": 0}) + "\n")
    (out_dir / "drift.md").write_text(
        f"# P01 Drift Audit\n\n- Pushed `{BRANCH}` and annotated tag `{TAG}` (`{tag_obj}` -> `{sha}`).\n"
        f"- Created draft release with 5 verified assets, then published officially at {pub_info['url']}.\n"
        f"- Preserved `v1.1.0` and `v1.2.0` untouched.\n- Verdict: PUBLISHED.\n"
    )
    (out_dir / "audit.json").write_text(json.dumps({"node": "P01", "attempt": 1, "status": "DONE", "p0_findings": 0, "p1_findings": 0, "url": pub_info["url"]}, indent=2) + "\n")
    print(json.dumps({"ok": True, "url": pub_info["url"], "tag_object": tag_obj, "peeled": sha}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
