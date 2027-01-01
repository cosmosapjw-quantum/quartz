#!/usr/bin/env python3
"""Write the observed C10 science/backup closure; publish it as a later phase."""

from pathlib import Path
import datetime
import json
import subprocess
import common158 as c


def identity(path):
    path = Path(path)
    return dict(path=str(path), sha256=c.sha(path), bytes=path.stat().st_size)


def git_at(path, *args):
    return subprocess.check_output(["git", *args], cwd=path, text=True).strip()


def main():
    pub = c.rows(c.BACKUP / "PUBLICATION158.jsonl")
    if [x["stage"] for x in pub] != c.ORDER:
        raise ValueError("twenty ordered stage publications are not complete")
    if [x["stage"] for x in c.rows(c.D / "STAGES158.jsonl")] != c.ORDER:
        raise ValueError("stage admission order is not the declared theory-first unit")
    last = pub[-1]
    if c.git("rev-parse", "HEAD") != last["head"]:
        raise ValueError("attestation must start at published C10")
    if (
        c.git("ls-remote", "origin", "refs/heads/" + c.BRANCH).split()[0]
        != last["head"]
    ):
        raise ValueError("remote C10 is not the expected source")
    restore = c.read(c.BACKUP / "RESTORE_C10158.json")
    if (
        restore["status"] != "completed"
        or restore["head"] != last["head"]
        or restore["tree"] != last["tree"]
    ):
        raise ValueError(
            "observed backup restore does not bind the final scientific source"
        )
    if restore["manifest_sha256"] != last["manifest_sha256"]:
        raise ValueError("restore consumed a different stage manifest")
    if c.sha(c.BACKUP / last["manifest"]) != last["manifest_sha256"]:
        raise ValueError("C10 manifest changed after restore")
    if c.sha(c.BACKUP / last["bundle"]) != last["bundle_sha256"]:
        raise ValueError("C10 backup bundle changed after restore")
    sources = {}
    for name in (
        "MATHHARNESS158.json",
        "HARNESS_SUMMARY158.json",
        "ANALYSIS158.json",
        "MUTATIONS158.json",
        "WEIGHT_TRANSITIONS158.json",
        "C09_CLAIM_AUDIT158.json",
        "HEAD_ANALYSIS158.json",
        "HEAD_REPLAY158.json",
        "ENGINE_ANALYSIS_INPUTS158.json",
        "REFRESH_WORK_FRONTIER158.json",
        "NEXT159.md",
    ):
        sources[name] = identity(c.D / name)
    harness = c.read(c.D / "HARNESS_SUMMARY158.json")
    if harness["stage"] != "C10" or harness["current_candidates"] != 20:
        raise ValueError("final twenty-candidate materialization not observed")
    if harness["original_P2_promoted"] is not False:
        raise ValueError("unexpected P2 promotion")
    originals = {
        "canonical": Path("/home/cosmosapjw/Dropbox/personal_projects/quartz"),
        "origin157": c.ROOT.parent / "quartz_origin157_teacher_cache_20261206",
    }
    unchanged = {}
    for name, path in originals.items():
        expected = c.BASE if name == "canonical" else c.PARENT
        status = git_at(path, "status", "--porcelain", "--untracked-files=no")
        head = git_at(path, "rev-parse", "HEAD")
        if head != expected or status:
            raise ValueError("original source worktree changed: " + name)
        unchanged[name] = dict(
            path=str(path),
            head=head,
            tree=git_at(path, "rev-parse", "HEAD^{tree}"),
            tracked_clean=True,
            branch=git_at(path, "branch", "--show-current"),
        )
    anchors = c.anchor_check()
    phases = c.rows(c.BACKUP / "PHASE_PUBLICATION158.jsonl")
    value = dict(
        schema="origin158_final_attestation/v1",
        status="completed",
        observed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        scientific_head=last["head"],
        scientific_tree=last["tree"],
        original_worktrees=unchanged,
        stage_order=c.ORDER,
        stage_publications=pub,
        intermediate_phase_publications=phases,
        science_command_snapshot=identity(c.RUN / "SCIENCE_COMMAND_SNAPSHOT158.json"),
        science_totals=c.read(c.RUN / "SCIENCE_COMMAND_SNAPSHOT158.json")["totals"],
        actual_C10_harness_summary=harness,
        source_identities=sources,
        actual_C08_materialization_replay=identity(
            c.RUN / "C08_MATERIALIZATION_VERIFICATION158.json"
        ),
        restoration=identity(c.BACKUP / "RESTORE_C10158.json"),
        restoration_scope={
            k: restore[k]
            for k in (
                "status",
                "stage",
                "head",
                "tree",
                "required_objects",
                "origin158_all_objects_readback",
                "origin158_all_bytes_readback",
                "parent_evidence",
                "runtime_dependency",
            )
        },
        restore_probe=restore["probe"],
        historical_anchors=anchors,
        protected_skeleton_bytes=True,
        original_P2_promoted=False,
        decision="primary adaptive optimizer not adopted; retain exact consumer code, negative evidence and separate same-F memory-search diagnostic",
        next_research="NEXT159.md; new theory-first complete cycle on a fresh panel",
        final_publication="this observed C10 closure is to be backed and published as a closed post-C10 phase; that later phase supplies its own exact remote HEAD receipt",
        duplicate_policy="remove only verified ancestor cumulative bundles after new bundle/raw readback and remote verification; retain manifests, unique CAS and parent dependencies",
        attestation_source=identity(__file__),
    )
    for path in (
        c.D / "FINAL_ATTESTATION158.json",
        c.RUN / "FINAL_ATTESTATION158.json",
        c.BACKUP / "FINAL_ATTESTATION158.json",
    ):
        c.write(path, value)
    c.sync_directory(c.BACKUP)
    print(
        json.dumps(
            {
                "status": "completed",
                "head": last["head"],
                "attestation": identity(c.BACKUP / "FINAL_ATTESTATION158.json"),
                "restore": value["restoration"],
                "stages": len(pub),
                "phases_before_attestation": len(phases),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
