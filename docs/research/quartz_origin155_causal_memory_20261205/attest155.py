"""Bind completed Origin155 publication, restore, cleanup and observed CI.

Run after the C10 commit. The receipt is written outside that commit; scientific
trials and MathHarness updates are never rerun by this reader.
"""

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path("/home/cosmosapjw/quantum/research/quartz_origin155_causal_memory_20261205")
D = ROOT / "docs/research/quartz_origin155_causal_memory_20261205"
EXTERNAL = Path("/mnt/extdrive/QuartzResearch/quartz_origin155_causal_memory_backups")
PARENT = ROOT.parent / "quartz_origin154_cpu_memory_20261205"
BASE = "25db97642444e38c74facf7eca6fa0ad120a681f"
BRANCH = "research/quartz-origin155-causal-memory-20261205"
STAGES = [f"R{i:02d}" for i in range(1, 11)] + [f"C{i:02d}" for i in range(1, 11)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-head", required=True)
    parser.add_argument("--cleanup", type=Path, required=True)
    parser.add_argument("--ci", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.output.parent.resolve().is_relative_to(EXTERNAL.resolve())
    assert not args.output.exists(), "retain previous attestation attempts"
    pub = lines(EXTERNAL / "PUBLICATION155.jsonl")
    stages, drift = lines(D / "STAGES155.jsonl"), lines(D / "DRIFT155.jsonl")
    h = read(D / "MATHHARNESS155.json")
    for rows in (pub, stages, drift, h["stage_history"]):
        assert [r["stage"] for r in rows] == STAGES
    latest = pub[-1]
    head, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    assert head == args.expected_head == latest["head"] == latest["remote"]
    assert tree == latest["tree"] and git("branch", "--show-current") == BRANCH
    assert git("ls-remote", "origin", "refs/heads/" + BRANCH).split()[0] == head
    assert not git("status", "--porcelain"), "C10 worktree is not clean"
    assert git("rev-parse", "HEAD", cwd=PARENT) == BASE
    assert not git("status", "--porcelain", cwd=PARENT)
    for name in (
        "quartz_idea_foundry_skeleton.zip",
        "quartz_idea_foundry_skeleton.patch",
        "src/mcts/state151.rs",
        "src/mcts/memory154.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
    ):
        assert git("hash-object", name) == git("rev-parse", BASE + ":" + name)
    native_changes = git("diff", "--name-only", BASE, "--", "src").splitlines()
    assert set(native_changes) <= {
        "src/mcts/memory155.rs",
        "src/mcts/memory153.rs",
        "src/mcts/state152.rs",
    }
    anchors = drift[-1]["anchors"]
    for anchor in anchors:
        raw = subprocess.check_output(
            ["git", "show", anchor["commit"] + ":" + anchor["path"]], cwd=ROOT
        )
        assert hashlib.sha256(raw).hexdigest() == anchor["sha256"]
    assert len(h["candidates"]) == 20 and len(h["components"]) == 5290
    empirical = {k: v for k, v in h["evidence"].items() if v["kind"] == "empirical"}
    assert (
        len(empirical) == 17
        and sha(D / "MATHHARNESS155.json") == latest["mathharness_sha"]
    )
    readback_path = EXTERNAL / "READBACK-C10.json"
    restored = read(readback_path)
    assert (
        restored["status"] == "implementation_verified" and restored["stage"] == "C10"
    )
    assert restored["head"] == head and restored["tree"] == tree
    assert Path(restored["backup_directory_used"]).resolve() == EXTERNAL.resolve()
    assert (
        restored["manifest_sha256"]
        == latest["manifest_sha"]
        == sha(EXTERNAL / latest["manifest"])
    )
    assert restored["cas_objects_checked"] == latest["cas_unique_objects_verified"]
    assert (
        restored["data_paths_restored"]
        == latest["data_files"]
        == restored["data_file_modes_and_sizes_verified"]
    )
    cleanup, ci = read(args.cleanup), read(args.ci)
    assert (
        cleanup["status"] == "verified_duplicates_removed" and cleanup["head"] == head
    )
    assert cleanup["tree"] == tree and cleanup["readback_sha256"] == sha(readback_path)
    assert ci["head_sha"] == head, "CI observation must bind this exact commit"
    expected_removed = {
        str(ROOT.parent / "quartz_origin155_backup_hot_20261205"),
        str(ROOT.parent / "quartz_origin155_backup_hot_20261205_operations"),
    }
    assert set(cleanup["removed_paths"]) == expected_removed
    assert all(
        not Path(p).exists() and not Path(p).is_symlink() for p in expected_removed
    )
    artifact_names = (
        "REPORT155.md",
        "RESULTS155.json",
        "FINAL_HARNESS_PROJECTION155.json",
        "CREDIT_RECEIPT155.json",
        "IMPLEMENTATION_STATUS155.json",
        "NEXT156_SPEC.md",
        "PERFORMANCE155.svg",
        "PERFORMANCE155.png",
        "C09_REVIEW155.json",
        "READBACK-C09.json",
        "THEORY_FREEZE155.json",
        "DESIGN_FREEZE155.json",
        "RELEASE155.json",
        "CLOSING_DIAGNOSTICS155.json",
    )
    result = dict(
        schema="quartz_origin155_final_exact_head_attestation/v1",
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        reporting_timezone="Asia/Seoul",
        head=head,
        tree=tree,
        branch=BRANCH,
        parent_head=BASE,
        repository="https://github.com/cosmosapjw-quantum/quartz",
        twenty_stage_order=STAGES,
        publications=pub,
        remote_head_verified=head,
        worktree_clean=True,
        parent_worktree_clean_and_protected_assets_unchanged=True,
        original_motivation_anchors=anchors,
        changed_native_paths=native_changes,
        empirical_events=len(empirical),
        context_qualified_components=len(h["components"]),
        candidate_count=len(h["candidates"]),
        mathharness_sha256=latest["mathharness_sha"],
        final_artifact_sha256={name: sha(D / name) for name in artifact_names},
        source_sha256=sha(__file__),
        external_backup=str(EXTERNAL),
        external_C10_readback_sha256=sha(readback_path),
        external_C10_readback=restored,
        cleanup_receipt_sha256=sha(args.cleanup),
        cleanup=cleanup,
        exact_head_CI_observation_sha256=sha(args.ci),
        exact_head_CI_observation=ci,
        claim_scope="Completed finite research cycle and scoped code/data restore; empirical benefits and unresolved CI retain their own stated scope.",
        not_claimed=[
            "global playing-strength improvement",
            "population noninferiority",
            "original P2 30 percent neural-evaluation reduction with its preregistered confidence interval",
            "CTM/CMM/SNN architecture replication",
            "complete OS or Python environment image restoration",
            "full training rerun from restored artifacts",
            "Dropbox cloud synchronization",
        ],
    )
    args.output.write_text(
        json.dumps(
            result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    )
    print(
        json.dumps(
            dict(
                path=str(args.output),
                sha256=sha(args.output),
                bytes=args.output.stat().st_size,
                head=head,
                tree=tree,
                stages=len(pub),
                status="attested_with_explicit_scopes",
            )
        )
    )


if __name__ == "__main__":
    main()
