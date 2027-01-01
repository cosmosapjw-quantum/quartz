#!/usr/bin/env python3
"""QUARTZ v1.3 P02 Post-Release Clean Re-Download, Integrity, Dual-Model GPU Smoke & Rollback Verification (`RELEASE_VERIFIED`)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
RUN = Path.home() / "quantum/research/quartz_v13_20261220_run"
EXT = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220")
REL13 = EXT / "backups/release_v13"
REL12 = Path("/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups/release")
REPO = "cosmosapjw-quantum/quartz"
TAG = "v1.3.0"
V12_COMMIT = "2cf67f9b14be72e47a03e8064bb44ad38b49ecad"
V12_BIN_SHA = "d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e"


def _sha(p: Path) -> str:
    with p.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> int:
    if not __debug__:
        raise RuntimeError("recovery refuses optimized interpreter")
    sys.path.insert(0, str(SRC))
    from tools.v13.recovery import gate

    active = gate("P02")
    out_dir = RUN / "attempt-1/P02"
    raw = out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    pub = json.loads((RUN / "attempt-1/P01/publish.json").read_text())
    approval = json.loads((RUN / "attempt-1/A01/approval.json").read_text())
    restore = json.loads((RUN / "attempt-1/A02/restore.json").read_text())
    if not (
        approval["verdict"] == "PRODUCTION_RELEASE_APPROVED"
        and restore["status"] == "RC_VERIFIED"
    ):
        raise AssertionError("P02 check line 36")

    remote_peeled = (
        sp.check_output(
            ["git", "-C", str(SRC), "ls-remote", "origin", f"refs/tags/{TAG}^{{}}"],
            text=True,
        )
        .strip()
        .split()[0]
    )
    if not (remote_peeled == approval["commit"]):
        raise AssertionError("P02 check line 39")

    from tools.v13 import rec_io

    rec_io.ensure_hdd_dirs()
    dl = rec_io.HDD_TMP / "p02_download"
    unpack = rec_io.HDD_TMP / "p02_unpack"
    for d in (dl, unpack):
        if d.exists():
            shutil.rmtree(d)
    dl.mkdir(parents=True)
    unpack.mkdir(parents=True)
    py = str(SRC / "venv/bin/python")
    env_clean = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    try:
        sp.run(
            ["gh", "release", "download", TAG, "-R", REPO, "--dir", str(dl)], check=True
        )
        dl_files = {f.name: _sha(f) for f in sorted(dl.iterdir()) if f.is_file()}
        if not (len(dl_files) == 5 and dl_files == pub["assets"] == restore["assets"]):
            raise AssertionError(dl_files)
        sp.run(
            ["sha256sum", "--quiet", "-c", "release-assets.sha256"], cwd=dl, check=True
        )
        sp.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=dl, check=True)
        for fn in dl_files:
            sp.run(["cmp", str(REL13 / fn), str(dl / fn)], check=True)

        # Unpack downloaded v1.3.0 & v1.2.0 and test dual-model GPU smoke + rollback
        for ver, pkg_dir, exp_commit in (
            ("1.3.0", dl, approval["commit"]),
            ("1.2.0", REL12, V12_COMMIT),
        ):
            d = unpack / ver
            (d / "tree").mkdir(parents=True)
            (d / "work").mkdir(parents=True)
            sp.run(
                ["tar", "-xzf", str(pkg_dir / "quartz-release.tar.gz"), "-C", str(d)],
                check=True,
            )
            sp.run(["sha256sum", "--quiet", "-c", "CHECKSUMS.txt"], cwd=d, check=True)
            sp.run(
                [
                    "tar",
                    "-xf",
                    str(d / "source/quartz-source.tar"),
                    "-C",
                    str(d / "tree"),
                ],
                check=True,
            )
            p_ga = sp.Popen(
                ["git", "-C", str(SRC), "archive", exp_commit], stdout=sp.PIPE
            )
            p_cmp = sp.run(
                ["cmp", "-", str(d / "source/quartz-source.tar")], stdin=p_ga.stdout
            )
            if not (p_ga.wait() == 0 and p_cmp.returncode == 0):
                raise AssertionError("P02 check line 70")

        ver_out = sp.check_output(
            [str(unpack / "1.3.0/bin/mcts_demo"), "--version"], text=True
        ).strip()
        if not ("1.3.0" in ver_out and "1.1" in ver_out):
            raise AssertionError(ver_out)

        seq = []
        for idx, ver in enumerate(("1.3.0", "1.2.0", "1.3.0"), 1):
            r_out = sp.check_output(
                [
                    "timeout",
                    "120",
                    py,
                    "-I",
                    "-B",
                    str(unpack / "1.3.0/gpu_smoke.py"),
                    ver,
                ],
                cwd=unpack / ver,
                env=env_clean,
                text=True,
            )
            (raw / f"post_smoke_{idx}_{ver}.json").write_text(r_out)
            seq.append(json.loads(r_out))
        if not (
            [x["binary_sha256"] for x in seq]
            == [approval["binary"], V12_BIN_SHA, approval["binary"]]
        ):
            raise AssertionError("P02 check line 83")
        for x in seq:
            if not (
                {m["sha256"] for m in x["gpu"]} == set(approval["models"].values())
            ):
                raise AssertionError("P02 check line 85")

        out = {
            "schema": "quartz_v13_p02_postrelease/1",
            "node": "P02",
            "attempt": 1,
            "status": "RELEASE_VERIFIED",
            "url": pub["url"],
            "tag": TAG,
            "tag_object": pub["tag_object"],
            "commit": approval["commit"],
            "binary": approval["binary"],
            "binary_version_output": ver_out,
            "assets": dl_files,
            "download_verified": True,
            "inner_checksums": True,
            "outer_checksums": True,
            "git_archive_match": True,
            "cpu": True,
            "gpu": True,
            "rollback": True,
            "switch_sequence_binaries": [x["binary_sha256"] for x in seq],
        }
        (out_dir / "postrelease.json").write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n"
        )
        (out_dir / "commands.jsonl").write_text(
            json.dumps(
                {
                    "label": "p02_postrelease",
                    "argv": ["./venv/bin/python", "-B", "tools/v13/p02_postrelease.py"],
                    "rc": 0,
                }
            )
            + "\n"
        )
        (out_dir / "drift.md").write_text(
            f"# P02 Drift Audit\n\n- Re-downloaded all 5 GitHub Release assets for `{TAG}` ({pub['url']}) into empty dir; byte-identical to approved release.\n"
            f"- Verified outer/inner checksums, `git archive`, `--version` (`{ver_out}`), live dual-model GPU smoke, and `v1.3.0 -> v1.2.0 -> v1.3.0` rollback.\n"
            f"- Status: `RELEASE_VERIFIED`.\n"
        )
        (out_dir / "node_review.json").write_text(
            json.dumps(
                {
                    "node": "P02",
                    "source": approval["commit"],
                    "P0": [],
                    "P1": [],
                    "independent_check": True,
                    "result": "VERIFIED",
                    "command_evidence": "commands.jsonl",
                    "scope": "Post-release clean GitHub re-download, checksum verification, git archive match, dual-model GPU smoke, and rollback.",
                },
                indent=2,
            )
            + "\n"
        )
        (out_dir / "audit.json").write_text(
            json.dumps(
                {
                    "node": "P02",
                    "attempt": 1,
                    "status": "DONE",
                    "p0_findings": 0,
                    "p1_findings": 0,
                    "release_status": "RELEASE_VERIFIED",
                    "url": pub["url"],
                },
                indent=2,
            )
            + "\n"
        )
        print(json.dumps({"ok": True, "status": "RELEASE_VERIFIED", "url": pub["url"]}))
        return 0
    finally:
        shutil.rmtree(dl, ignore_errors=True)
        shutil.rmtree(unpack, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
