#!/usr/bin/env python3
"""QUARTZ v1.3 transactional node closer implementing OPERATIONS.md + check_plan.py journal contract.

Performs:
1. Validate required files in $RUN/attempt-<attempt>/<node>/ (drift.md, audit.json, commands.jsonl, DAG output).
2. Copy public-safe evidence files into $EV/runs/v13/attempt-<attempt>/<node>/ (reject $HOME leaks & large blobs).
3. Commit & fast-forward push research branch (if dirty) and evidence body commit; confirm via `git ls-remote`.
4. Build & restore-verify external backup on /mnt/extdrive/QuartzResearch/quartz_v13_20261220/backups/
   (research.bundle from BASE_COMMIT, evidence.bundle, latest.zip via research-storage, immutable arrays/models/sqlite),
   probe Debian backup target once if configured, and write MANIFEST.sha256.
5. Append one LF-terminated canonical JSON record to $RUN/journal.jsonl and $EV/runs/v13/journal.jsonl,
   commit & push journal commit to evidence branch, confirm remote SHA, update journal_ack/latest_ack.json,
   and run `check_plan.py --spec ... --run ... --tip ...`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

HOME = str(Path.home())
Q = Path(HOME) / "quantum/research"
SRC = Q / "quartz_v13_20261220"
EV = Q / "quartz_v13_20261220_evidence"
RUN = Q / "quartz_v13_20261220_run"
EXT_ROOT = Path("/mnt/extdrive/QuartzResearch/quartz_v13_20261220")
BACKUP = EXT_ROOT / "backups"
PLAN_DIR = SRC / "docs/superpowers/plans/quartz-v1.3-20261220"
SPEC = SRC / "docs/production/PRODUCTION_GATES_SPEC.json"
RB = "research/quartz-v1.3-20261220"
EB = "evidence/quartz-v1.3-20261220"
BASE_COMMIT = "2cf67f9b14be72e47a03e8064bb44ad38b49ecad"
MAX_EV_FILE_BYTES = 2 * 1024 * 1024


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_cmd(
    cmd: list[str], cwd: Path | None = None, check: bool = True, capture: bool = True
) -> sp.CompletedProcess:
    return sp.run(cmd, cwd=cwd, check=check, text=True, capture_output=capture)


def git_out(repo: Path, *args: str) -> str:
    return run_cmd(["git", "-C", str(repo), *args]).stdout.strip()


def git_remote_sha(repo: Path, ref: str) -> str:
    out = git_out(repo, "ls-remote", "--exit-code", "origin", ref)
    return out.split()[0]


def load_dag() -> tuple[dict, dict, str]:
    dag_path = PLAN_DIR / "DAG.json"
    dag_sha = sha256_file(dag_path)
    dag = json.loads(dag_path.read_text(encoding="utf-8"))
    graph = {n["id"]: n for n in dag["nodes"]}
    ancestors: dict[str, set[str]] = {}
    for n in dag["nodes"]:
        k, deps = n["id"], n["parents"]
        ancestors[k] = set(deps).union(*(ancestors[p] for p in deps))
    return graph, ancestors, dag_sha


def replay_active_done(
    journal_path: Path, graph: dict, ancestors: dict, dag_sha: str
) -> tuple[dict[str, str], str]:
    if not journal_path.exists():
        return {}, "0" * 64
    raw = journal_path.read_bytes()
    if not raw:
        return {}, "0" * 64
    assert raw.endswith(b"\n") and b"\r" not in raw, "corrupt journal line endings"
    done: dict[str, str] = {}
    tip = "0" * 64
    for line in raw.splitlines():
        e = json.loads(line)
        assert e["prev"] == tip and e["dag_sha256"] == dag_sha, "journal chain mismatch"
        tip = hashlib.sha256(line).hexdigest()
        k, state = e["node"], e["state"]
        dirty = {k} | {x for x, a in ancestors.items() if k in a}
        for d in dirty:
            done.pop(d, None)
        if state == "DONE":
            done[k] = tip
    return done, tip


def probe_debian_backup() -> str:
    # Check SSH config hosts for a dedicated Debian backup target if present
    cfg = Path(HOME) / ".ssh/config"
    if cfg.is_file():
        hosts = re.findall(r"^\s*Host\s+([^\s*]+)", cfg.read_text(), re.M)
        for h in hosts:
            if h.lower() in ("debian", "debian-backup", "backup"):
                r = sp.run(
                    ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", h, "true"],
                    capture_output=True,
                )
                if r.returncode == 0:
                    return f"DEBIAN_REACHABLE:{h}"
    return "LOCAL_EXTDRIVE_VERIFIED_DEBIAN_UNREACHABLE"


def refresh_external_backup(
    node_dir: Path, node: str, attempt: int, ev_sha: str, rs_sha: str
) -> tuple[str, dict]:
    BACKUP.mkdir(parents=True, exist_ok=True)
    for sub in ("manifests", "arrays", "models", "sqlite", "journal_ack"):
        (BACKUP / sub).mkdir(exist_ok=True)
    assert os.path.ismount("/mnt/extdrive"), "/mnt/extdrive is not mounted!"

    # Copy immutable *.npz, *.pt, *.sqlite/.db assets out by SHA-256
    ext_index = {"arrays": {}, "models": {}, "sqlite": {}}
    for kind, pats in (
        ("arrays", ("*.npz",)),
        ("models", ("*.pt", "*.bin")),
        ("sqlite", ("*.sqlite", "*.sqlite3", "*.db")),
    ):
        for pat in pats:
            for p in sorted(RUN.glob(f"attempt-*/**/{pat}")):
                if not p.is_file() or p.is_symlink():
                    continue
                h = sha256_file(p)
                rel = str(p.relative_to(RUN))
                dst = BACKUP / kind / f"{h}{p.suffix}"
                if not dst.exists():
                    tmp = dst.with_suffix(dst.suffix + ".tmp")
                    shutil.copy2(p, tmp)
                    assert sha256_file(tmp) == h
                    os.replace(tmp, dst)
                ext_index[kind][rel] = h

    # Write bundles from BASE_COMMIT..RB and EB
    rb_new = BACKUP / "research.bundle.new"
    eb_new = BACKUP / "evidence.bundle.new"
    for p in (rb_new, eb_new):
        if p.exists():
            p.unlink()
    run_cmd(
        [
            "git",
            "-C",
            str(SRC),
            "bundle",
            "create",
            "-q",
            str(rb_new),
            f"{BASE_COMMIT}..{RB}",
        ]
    )
    run_cmd(["git", "-C", str(EV), "bundle", "create", "-q", str(eb_new), EB])
    # Verify research bundle prerequisites against BASE repo
    run_cmd(["git", "-C", str(SRC), "bundle", "verify", "-q", str(rb_new)])
    run_cmd(["git", "-C", str(EV), "bundle", "verify", "-q", str(eb_new)])

    # Zip non-heavy files under RUN (excluding nested zip/npz/sqlite/tmp/journal.jsonl tracked separately)
    zip_candidates: list[str] = []
    for p in sorted(RUN.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(RUN)
        if rel.parts[0] == "tmp" or p.name.endswith(".tmp"):
            continue
        if p.suffix.lower() in (
            ".zip",
            ".npz",
            ".pt",
            ".sqlite",
            ".sqlite3",
            ".db",
            ".gguf",
            ".pem",
            ".key",
        ):
            continue
        if p.name == "journal.jsonl":
            continue
        zip_candidates.append(str(rel))

    staging = BACKUP / "staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    zip_new = staging / "latest.zip"
    env = os.environ.copy()
    verified_hdd_root = Path(
        sp.check_output(
            [str(Path(HOME) / ".local/bin/research-backup-root")], text=True, timeout=10
        ).strip()
    )
    run_ident = hashlib.sha256(os.fsencode(RUN.resolve())).hexdigest()[:16]
    managed_hdd_zip = (
        verified_hdd_root / "repositories" / run_ident / "quartz-v13-run" / "latest.zip"
    )
    prev_zip = managed_hdd_zip if managed_hdd_zip.exists() else (BACKUP / "latest.zip")
    if prev_zip.exists():
        env["REVIEWED_PREVIOUS_SHA256"] = sha256_file(prev_zip)
    if zip_candidates:
        zres = sp.run(
            [
                str(Path(HOME) / ".local/bin/research-storage"),
                "backup",
                "quartz-v13-run",
                *zip_candidates,
            ],
            cwd=RUN,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        z_sha, z_path_s = zres.stdout.strip().splitlines()[-1].split(None, 1)
        z_path = Path(z_path_s)
        assert z_path.is_file() and sha256_file(z_path) == z_sha, (
            f"managed backup zip mismatch: {z_path}"
        )
        shutil.copy2(z_path, zip_new)
        assert sha256_file(zip_new) == z_sha, "copied staging latest.zip sha mismatch"
    else:
        raise RuntimeError("no files to archive in RUN")

    # Restore-verify in temp dir on verified ext4 backup HDD (keeps / free and avoids FUSE bottlenecks)
    tmp_parent = z_path.parent
    with tempfile.TemporaryDirectory(dir=tmp_parent, prefix=".restore_check_") as td:
        tdir = Path(td)
        tree = tdir / "tree"
        tree.mkdir()
        run_cmd(["unzip", "-q", str(zip_new), "-d", str(tree)])
        sums = json.loads((tree / "SHA256SUMS.json").read_text())
        for rel, h in sums.items():
            assert sha256_file(tree / rel) == h, f"zip restore mismatch: {rel}"
        # Verify evidence bundle clone matches ev_sha
        ev_clone = tdir / "ev.git"
        run_cmd(["git", "clone", "-q", "--bare", str(eb_new), str(ev_clone)])
        assert git_out(ev_clone, "rev-parse", EB) == ev_sha, (
            "evidence bundle tip mismatch"
        )

    # Also store raw manifest of this node directory
    raw_lines = []
    for p in sorted(node_dir.rglob("*")):
        if p.is_file() and not p.is_symlink():
            raw_lines.append(f"{sha256_file(p)}  {p.relative_to(node_dir)}")
    raw_manifest_path = BACKUP / "manifests" / f"attempt-{attempt}_{node}.sha256"
    raw_manifest_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    # Save ext_index
    (BACKUP / "ext_assets.json").write_text(
        json.dumps(ext_index, indent=2, sort_keys=True) + "\n"
    )

    os.replace(rb_new, BACKUP / "research.bundle")
    os.replace(eb_new, BACKUP / "evidence.bundle")
    os.replace(zip_new, BACKUP / "latest.zip")
    shutil.rmtree(staging, ignore_errors=True)

    manifest_lines = []
    for name in ("research.bundle", "evidence.bundle", "latest.zip", "ext_assets.json"):
        manifest_lines.append(f"{sha256_file(BACKUP / name)}  {name}")
    manifest_path = BACKUP / "MANIFEST.sha256"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    m_sha = sha256_file(manifest_path)

    sync_status = probe_debian_backup()
    meta = {
        "backup_dir": str(BACKUP),
        "manifest_sha256": m_sha,
        "research_bundle_sha256": sha256_file(BACKUP / "research.bundle"),
        "evidence_bundle_sha256": sha256_file(BACKUP / "evidence.bundle"),
        "latest_zip_sha256": sha256_file(BACKUP / "latest.zip"),
        "zip_files": len(zip_candidates),
        "restore_verified": True,
        "sync_status": sync_status,
        "ev_sha": ev_sha,
        "rs_sha": rs_sha,
    }
    return m_sha, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("node")
    ap.add_argument("attempt", type=int)
    ap.add_argument("state", choices=("DONE", "FAILED", "HOLD", "INVALIDATE"))
    ap.add_argument("message")
    ap.add_argument("--rc-sha256")
    ap.add_argument("--reason")
    ap.add_argument("--skip-src-commit", action="store_true")
    ap.add_argument("--allow-extra-files", nargs="*", default=[])
    args = ap.parse_args()

    graph, ancestors, dag_sha = load_dag()
    assert args.node in graph, f"unknown node {args.node}"
    journal_run = RUN / "journal.jsonl"
    journal_ev = EV / "runs/v13/journal.jsonl"
    done, prev_tip = replay_active_done(journal_run, graph, ancestors, dag_sha)

    if args.state == "INVALIDATE":
        assert args.reason and args.reason.strip(), "--reason required for INVALIDATE"
        event = {
            "node": args.node,
            "state": "INVALIDATE",
            "dag_sha256": dag_sha,
            "prev": prev_tip,
            "reason": args.reason.strip(),
        }
        line = json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8")
        new_tip = hashlib.sha256(line).hexdigest()
        journal_run.write_bytes(
            (journal_run.read_bytes() if journal_run.exists() else b"") + line + b"\n"
        )
        journal_ev.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(journal_run, journal_ev)
        run_cmd(["git", "-C", str(EV), "add", "runs/v13/journal.jsonl"])
        run_cmd(
            [
                "git",
                "-C",
                str(EV),
                "commit",
                "-q",
                "-m",
                f"journal(v13 INVALIDATE {args.node}): {args.message}",
            ]
        )
        run_cmd(["git", "-C", str(EV), "push", "-q", "origin", EB])
        ev_tip = git_out(EV, "rev-parse", "HEAD")
        assert ev_tip == git_remote_sha(EV, f"refs/heads/{EB}")
        shutil.copyfile(journal_run, BACKUP / "journal_ack/journal.jsonl")
        (BACKUP / "journal_ack/latest_ack.json").write_text(
            json.dumps(
                {
                    "tip": new_tip,
                    "evidence_commit": ev_tip,
                    "node": args.node,
                    "state": "INVALIDATE",
                    "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
                indent=2,
            )
            + "\n"
        )
        print(
            json.dumps(
                {
                    "node": args.node,
                    "state": "INVALIDATE",
                    "tip": new_tip,
                    "evidence_commit": ev_tip,
                }
            )
        )
        return 0

    node_dir = RUN / f"attempt-{args.attempt}" / args.node
    assert node_dir.is_dir(), f"missing node dir {node_dir}"
    required = ["drift.md", "audit.json", "commands.jsonl"]
    if args.state == "DONE":
        required.append(graph[args.node]["output"])
    required.extend(args.allow_extra_files)
    # Include all non-empty top-level files <= MAX_EV_FILE_BYTES (unless heavy binary)
    files_map: dict[str, str] = {}
    for name in sorted(set(required)):
        p = node_dir / name
        assert p.is_file() and not p.is_symlink() and p.stat().st_size > 0, (
            f"missing/empty required file: {p}"
        )
        files_map[name] = sha256_file(p)

    # Check parents are active DONE
    parents_map = {}
    for parent in graph[args.node]["parents"]:
        assert parent in done, f"parent {parent} not active DONE for {args.node}"
        parents_map[parent] = done[parent]

    # Commit & push research branch if dirty (forbidden after F01 is frozen!)
    if not args.skip_src_commit:
        dirty = git_out(SRC, "status", "--porcelain", "--untracked-files=all")
        if dirty:
            # Verify src/games untouched
            run_cmd(
                [
                    "git",
                    "-C",
                    str(SRC),
                    "diff",
                    "--exit-code",
                    "aa2e1332ad672907ab765244f3516be2a561b5a1",
                    "HEAD",
                    "--",
                    "src/games",
                ]
            )
            assert not git_out(
                SRC, "status", "--porcelain", "--untracked-files=all", "--", "src/games"
            ), "src/games dirty!"
            if "F01" in done and args.node != "F01":
                raise RuntimeError(
                    "RC is frozen at F01; refusing to commit to research branch!"
                )
            run_cmd(["git", "-C", str(SRC), "add", "-A"])
            # Double check staged diff excludes venv and caches
            staged = git_out(SRC, "diff", "--cached", "--name-only").splitlines()
            for s in staged:
                assert not s.startswith("venv") and not s.startswith("target"), (
                    f"refusing to stage {s}"
                )
            run_cmd(
                [
                    "git",
                    "-C",
                    str(SRC),
                    "commit",
                    "-q",
                    "-m",
                    f"v13({args.node} attempt-{args.attempt}): {args.message}",
                ]
            )

    # Verify src/games invariant always
    run_cmd(
        [
            "git",
            "-C",
            str(SRC),
            "diff",
            "--exit-code",
            "aa2e1332ad672907ab765244f3516be2a561b5a1",
            "HEAD",
            "--",
            "src/games",
        ]
    )
    run_cmd(["git", "-C", str(SRC), "push", "-q", "origin", RB])
    rs_sha = git_out(SRC, "rev-parse", "HEAD")
    assert rs_sha == git_remote_sha(SRC, f"refs/heads/{RB}"), (
        "research push verification failed"
    )

    # Copy small public-safe artifacts into evidence branch
    dst_ev = EV / "runs/v13" / f"attempt-{args.attempt}" / args.node
    dst_ev.mkdir(parents=True, exist_ok=True)
    for name in files_map:
        p = node_dir / name
        if p.stat().st_size <= MAX_EV_FILE_BYTES and p.suffix.lower() not in (
            ".pt",
            ".bin",
            ".npz",
            ".sqlite",
            ".db",
            ".zip",
        ):
            txt = p.read_bytes()
            if HOME.encode("utf-8") in txt:
                # Write sanitized copy for public evidence branch? No — keep exact bytes so hashes match raw manifest,
                # so fail loudly and require scripts to write "~/"!
                raise RuntimeError(
                    f"HOME path leaked into {p}; sanitize before closing node!"
                )
            shutil.copy2(p, dst_ev / name)

    raw_manifest_lines = []
    for p in sorted(node_dir.rglob("*")):
        if p.is_file() and not p.is_symlink():
            raw_manifest_lines.append(f"{sha256_file(p)}  {p.relative_to(node_dir)}")
    (dst_ev / "raw_manifest.sha256").write_text(
        "\n".join(raw_manifest_lines) + "\n", encoding="utf-8"
    )

    run_cmd(
        ["git", "-C", str(EV), "add", f"runs/v13/attempt-{args.attempt}/{args.node}"]
    )
    diff_cached = sp.run(["git", "-C", str(EV), "diff", "--cached", "--quiet"])
    if diff_cached.returncode != 0:
        run_cmd(
            [
                "git",
                "-C",
                str(EV),
                "commit",
                "-q",
                "-m",
                f"evidence(v13 attempt-{args.attempt}/{args.node}): {args.message}",
            ]
        )
    run_cmd(["git", "-C", str(EV), "push", "-q", "origin", EB])
    ev_sha = git_out(EV, "rev-parse", "HEAD")
    assert ev_sha == git_remote_sha(EV, f"refs/heads/{EB}"), (
        "evidence body push verification failed"
    )

    # Backup + restore check
    backup_manifest_sha, backup_meta = refresh_external_backup(
        node_dir, args.node, args.attempt, ev_sha, rs_sha
    )

    # Compose canonical check_plan.py journal event
    event: dict = {
        "attempt": args.attempt,
        "backup_manifest": backup_manifest_sha,
        "dag_sha256": dag_sha,
        "evidence": ev_sha,
        "files": files_map,
        "node": args.node,
        "parents": parents_map,
        "prev": prev_tip,
        "source": rs_sha,
        "state": args.state,
    }
    if args.state == "DONE" and (args.node == "F01" or "F01" in ancestors[args.node]):
        rc_val = args.rc_sha256
        if args.node == "F01":
            rc_val = files_map["freeze.json"]
        assert rc_val and re.fullmatch(r"[a-f0-9]{64}", rc_val), (
            "--rc-sha256 required post-F01"
        )
        event["rc_sha256"] = rc_val

    line = json.dumps(event, sort_keys=True, separators=(",", ":")).encode("utf-8")
    new_tip = hashlib.sha256(line).hexdigest()
    prev_bytes = journal_run.read_bytes() if journal_run.exists() else b""
    journal_run.write_bytes(prev_bytes + line + b"\n")
    journal_ev.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(journal_run, journal_ev)

    run_cmd(["git", "-C", str(EV), "add", "runs/v13/journal.jsonl"])
    run_cmd(
        [
            "git",
            "-C",
            str(EV),
            "commit",
            "-q",
            "-m",
            f"journal(v13 attempt-{args.attempt}/{args.node}): {args.state} ev={ev_sha[:12]} rs={rs_sha[:12]}",
        ]
    )
    run_cmd(["git", "-C", str(EV), "push", "-q", "origin", EB])
    ev_journal_sha = git_out(EV, "rev-parse", "HEAD")
    assert ev_journal_sha == git_remote_sha(EV, f"refs/heads/{EB}"), (
        "journal push verification failed"
    )

    # Persist journal ACK outside journal
    shutil.copyfile(journal_run, BACKUP / "journal_ack/journal.jsonl")
    ack = {
        "node": args.node,
        "attempt": args.attempt,
        "state": args.state,
        "tip": new_tip,
        "source": rs_sha,
        "evidence_body": ev_sha,
        "evidence_journal": ev_journal_sha,
        "backup": backup_meta,
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (BACKUP / "journal_ack/latest_ack.json").write_text(
        json.dumps(ack, indent=2, sort_keys=True) + "\n"
    )
    with (BACKUP / "journal_ack/acks.jsonl").open("a", encoding="utf-8") as af:
        af.write(json.dumps(ack, sort_keys=True, separators=(",", ":")) + "\n")

    # Verify with fixed check_plan.py!
    chk = run_cmd(
        [
            str(SRC / "venv/bin/python"),
            "-B",
            str(PLAN_DIR / "check_plan.py"),
            "--spec",
            str(SPEC),
            "--run",
            str(RUN),
            "--tip",
            new_tip,
        ]
    )
    print(chk.stdout)
    print(json.dumps({"ack": ack}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
