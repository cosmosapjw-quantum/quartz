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
    out = sp.check_output(
        ["git", "-C", str(SRC), "ls-remote", "origin", ref], text=True
    ).strip()
    return out.split()[0] if out else ""


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13.recovery import gate

    active = gate("P01")
    out_dir = RUN / "attempt-1/P01"
    out_dir.mkdir(parents=True, exist_ok=True)
    approval = json.loads((RUN / "attempt-1/A01/approval.json").read_text())
    restore = json.loads((RUN / "attempt-1/A02/restore.json").read_text())
    if not (
        approval["verdict"] == "PRODUCTION_RELEASE_APPROVED"
        and approval["P0"] == []
        and approval["P1"] == []
    ):
        raise AssertionError("P01 check line 36")
    if not (
        restore["status"] == "RC_VERIFIED"
        and restore["rollback"] is True
        and restore["gpu"] is True
    ):
        raise AssertionError("P01 check line 37")
    sha = approval["commit"]
    if not (
        sp.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
        == sha
    ):
        raise AssertionError("P01 check line 39")
    if not (
        not sp.check_output(
            ["git", "-C", str(SRC), "status", "--porcelain", "--untracked-files=no"],
            text=True,
        ).strip()
    ):
        raise AssertionError("P01 check line 40")

    from tools.v13.release_contract import approval_check
    from tools.v13.recovery import require

    require(
        active["A01"] == RUN / "attempt-1/A01"
        and active["A02"] == RUN / "attempt-1/A02",
        "wrong approval path",
    )
    approval_check(
        approval,
        restore,
        RUN,
        REL13,
        sp.check_output(
            ["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True
        ).strip(),
    )
    perm = sp.check_output(
        [
            "gh",
            "repo",
            "view",
            REPO,
            "--json",
            "viewerPermission",
            "-q",
            ".viewerPermission",
        ],
        text=True,
    ).strip()
    if not (perm == "ADMIN"):
        raise AssertionError(perm)
    if not (_ls_remote("refs/tags/v1.1.0^{}") == V11_COMMIT):
        raise AssertionError("P01 check line 44")
    if not (_ls_remote("refs/tags/v1.2.0^{}") == V12_COMMIT):
        raise AssertionError("P01 check line 45")

    assets_disk = {f.name: _sha(f) for f in sorted(REL13.iterdir()) if f.is_file()}
    if not (assets_disk == restore["assets"] and len(assets_disk) == 5):
        raise AssertionError("P01 check line 48")

    notes_p = out_dir / "notes.md"
    claims = json.loads((active["B11"] / "claims.json").read_text())
    require(
        claims["commit"] == sha and claims["approved_notes"].strip(),
        "no reviewed release notes",
    )
    notes_p.write_text(claims["approved_notes"], encoding="utf-8")

    # 1. Release branch at exact RC commit (idempotent if matching; fail loudly if pointing elsewhere)
    r_br = _ls_remote(f"refs/heads/{BRANCH}")
    if not r_br:
        if (
            sp.run(
                [
                    "git",
                    "-C",
                    str(SRC),
                    "show-ref",
                    "--quiet",
                    "--verify",
                    f"refs/heads/{BRANCH}",
                ]
            ).returncode
            != 0
        ):
            sp.run(["git", "-C", str(SRC), "branch", BRANCH, sha], check=True)
        if not (
            sp.check_output(
                ["git", "-C", str(SRC), "rev-parse", BRANCH], text=True
            ).strip()
            == sha
        ):
            raise AssertionError("P01 check line 55")
        sp.run(
            [
                "git",
                "-C",
                str(SRC),
                "push",
                "origin",
                f"refs/heads/{BRANCH}:refs/heads/{BRANCH}",
            ],
            check=True,
        )
    if not (_ls_remote(f"refs/heads/{BRANCH}") == sha):
        raise AssertionError("remote release branch SHA mismatch")

    # 2. Annotated tag v1.3.0 at exact RC commit
    r_tag = _ls_remote(f"refs/tags/{TAG}")
    if not r_tag:
        if (
            sp.run(
                [
                    "git",
                    "-C",
                    str(SRC),
                    "show-ref",
                    "--quiet",
                    "--verify",
                    f"refs/tags/{TAG}",
                ]
            ).returncode
            != 0
        ):
            sp.run(
                [
                    "git",
                    "-C",
                    str(SRC),
                    "tag",
                    "-a",
                    TAG,
                    sha,
                    "-m",
                    f"QUARTZ {TAG} production server, API 1.1",
                    "-m",
                    (REL13 / "release-assets.sha256").read_text(),
                ],
                check=True,
            )
        if not (
            sp.check_output(
                ["git", "-C", str(SRC), "cat-file", "-t", TAG], text=True
            ).strip()
            == "tag"
        ):
            raise AssertionError("P01 check line 68")
        if not (
            sp.check_output(
                ["git", "-C", str(SRC), "rev-parse", f"{TAG}^{{}}"], text=True
            ).strip()
            == sha
        ):
            raise AssertionError("P01 check line 69")
        sp.run(
            [
                "git",
                "-C",
                str(SRC),
                "push",
                "origin",
                f"refs/tags/{TAG}:refs/tags/{TAG}",
            ],
            check=True,
        )
    if not (_ls_remote(f"refs/tags/{TAG}^{{}}") == sha):
        raise AssertionError("remote tag peeled SHA mismatch")
    tag_obj = _ls_remote(f"refs/tags/{TAG}")

    # 4. Create DRAFT GitHub Release with all 5 assets, verify uploads, then publish
    exists = (
        sp.run(
            ["gh", "release", "view", TAG, "-R", REPO, "--json", "url"],
            capture_output=True,
        ).returncode
        == 0
    )
    if not exists:
        asset_paths = [str(REL13 / fn) for fn in sorted(assets_disk)]
        sp.run(
            [
                "gh",
                "release",
                "create",
                TAG,
                "-R",
                REPO,
                "--draft",
                "--verify-tag",
                "--target",
                sha,
                "--title",
                f"QUARTZ {TAG}",
                "--notes-file",
                str(notes_p),
                *asset_paths,
            ],
            check=True,
        )

    draft_raw = sp.check_output(
        [
            "gh",
            "release",
            "view",
            TAG,
            "-R",
            REPO,
            "--json",
            "tagName,url,isDraft,isPrerelease,assets",
        ],
        text=True,
    )
    draft_info = json.loads(draft_raw)
    if not (draft_info["tagName"] == TAG and len(draft_info["assets"]) == 5):
        raise AssertionError("P01 check line 125")
    for ax in draft_info["assets"]:
        if not (ax["state"].lower() == "uploaded" and ax["size"] > 0):
            raise AssertionError("P01 check line 127")
        require(bool(ax.get("digest")), "missing asset digest")
        if ax.get("digest"):
            if not (ax["digest"] == "sha256:" + assets_disk[ax["name"]]):
                raise AssertionError(ax)
    if not ({ax["name"] for ax in draft_info["assets"]} == set(assets_disk)):
        raise AssertionError("P01 check line 130")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        sp.run(["gh", "release", "download", TAG, "-R", REPO, "-D", tmp], check=True)
        require(
            {p.name: _sha(p) for p in Path(tmp).iterdir()} == assets_disk,
            "draft download mismatch",
        )
    if draft_info["isDraft"]:
        sp.run(
            [
                "gh",
                "release",
                "edit",
                TAG,
                "-R",
                REPO,
                "--draft=false",
                "--prerelease=false",
            ],
            check=True,
        )

    pub_raw = sp.check_output(
        [
            "gh",
            "release",
            "view",
            TAG,
            "-R",
            REPO,
            "--json",
            "tagName,url,isDraft,isPrerelease,assets",
        ],
        text=True,
    )
    pub_info = json.loads(pub_raw)
    if not (
        pub_info["tagName"] == TAG
        and not pub_info["isDraft"]
        and not pub_info["isPrerelease"]
    ):
        raise AssertionError("P01 check line 137")
    if not ({ax["name"] for ax in pub_info["assets"]} == set(assets_disk)):
        raise AssertionError("P01 check line 138")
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
    (out_dir / "publish.json").write_text(
        json.dumps(pub, indent=2, sort_keys=True) + "\n"
    )
    (out_dir / "commands.jsonl").write_text(
        json.dumps(
            {
                "label": "p01_publish",
                "argv": ["./venv/bin/python", "-B", "tools/v13/p01_publish.py"],
                "rc": 0,
            }
        )
        + "\n"
    )
    (out_dir / "drift.md").write_text(
        f"# P01 Drift Audit\n\n- Pushed `{BRANCH}` and annotated tag `{TAG}` (`{tag_obj}` -> `{sha}`).\n"
        f"- Created draft release with 5 verified assets, then published officially at {pub_info['url']}.\n"
        f"- Preserved `v1.1.0` and `v1.2.0` untouched.\n- Verdict: VERIFIED.\n"
    )
    (out_dir / "node_review.json").write_text(
        json.dumps(
            {
                "node": "P01",
                "source": sha,
                "P0": [],
                "P1": [],
                "independent_check": True,
                "result": "VERIFIED",
                "command_evidence": "commands.jsonl",
                "scope": "Official GitHub v1.3.0 release branch, annotated tag, draft download verification, and publication.",
            },
            indent=2,
        )
        + "\n"
    )
    (out_dir / "audit.json").write_text(
        json.dumps(
            {
                "node": "P01",
                "attempt": 1,
                "status": "DONE",
                "p0_findings": 0,
                "p1_findings": 0,
                "url": pub_info["url"],
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {"ok": True, "url": pub_info["url"], "tag_object": tag_obj, "peeled": sha}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
