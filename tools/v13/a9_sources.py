"""Immutable Git-object source lineage resolver for QUARTZ A9+.

Retires the Russian-doll `.before` file snapshot chain by resolving historical
digests and alpha.2 package blobs directly from immutable Git commit trees
while enforcing fail-closed validation on both the live workspace file and the
historical Git object.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from .dev_replay import digest, require

ROOT = Path(__file__).resolve().parents[2]
LINEAGE_PATH = ROOT / "docs/research/quartz-alpha9-20270102/source_lineage.json"
V13_LINEAGE_PATH = ROOT / "docs/research/quartz-v13-release-20270102/source_lineage_v13.json"
ALPHA2_CACHE = ROOT / ".pytest_cache/quartz-a9-historical-alpha2"
ALPHA9_COMMIT = "d969015d1d67cbbc1f9a32dfb865aca64e98c7c4"
COMMITS = {
    "alpha2": "07b28f51ad83d2cddcbd05e878081afaa2d90854",
    "alpha6": "47a067c53cce8f4a6b1d4ce39ac0161224f9c5ab",
    "alpha7": "f57b17a3de40947acdcf51caeaeb56c18fb4ecab",
    "alpha8": "38f216c913486f445b82485714ac854867026f50",
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_real(path: Path, expected: str, label: str) -> None:
    require(
        not path.is_symlink()
        and path.is_file()
        and path.resolve() == path
        and path.is_relative_to(ROOT)
        and digest(path) == expected,
        f"A9 source migration drift ({label}): {path}",
    )


def _load_lineage() -> dict[str, dict[str, Any]]:
    require(
        not LINEAGE_PATH.is_symlink()
        and LINEAGE_PATH.is_file()
        and LINEAGE_PATH.resolve() == LINEAGE_PATH
        and LINEAGE_PATH.is_relative_to(ROOT),
        f"A9 source lineage missing or unsafe: {LINEAGE_PATH}",
    )
    doc = json.loads(LINEAGE_PATH.read_bytes())
    require(doc.get("schema") == "quartz-a9-source-lineage-v1", "wrong A9 lineage schema")
    require(doc.get("commits") == COMMITS, "A9 historical commit pins changed")
    files = doc.get("files")
    require(type(files) is dict, "A9 lineage files must be a dict")
    return files


def _load_v13_lineage() -> dict[str, dict[str, Any]]:
    if not V13_LINEAGE_PATH.exists():
        return {}
    require(
        not V13_LINEAGE_PATH.is_symlink()
        and V13_LINEAGE_PATH.is_file()
        and V13_LINEAGE_PATH.resolve() == V13_LINEAGE_PATH
        and V13_LINEAGE_PATH.is_relative_to(ROOT),
        f"v1.3 source lineage unsafe: {V13_LINEAGE_PATH}",
    )
    doc = json.loads(V13_LINEAGE_PATH.read_bytes())
    require(doc.get("schema") == "quartz-v13-source-lineage-v1", "wrong v1.3 lineage schema")
    require(doc.get("base_commit") == ALPHA9_COMMIT, "v1.3 lineage base commit mismatch")
    files = doc.get("files")
    require(type(files) is dict, "v1.3 lineage files must be a dict")
    return files


def _git_blob(commit: str, rel_name: str) -> bytes:
    allowed = set(COMMITS.values()) | {ALPHA9_COMMIT}
    require(commit in allowed, f"unpinned commit: {commit}")
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "blob", f"{commit}:{rel_name}"],
        check=False,
        capture_output=True,
    )
    require(proc.returncode == 0, f"missing git blob {commit}:{rel_name}")
    return proc.stdout


def _verify_git_pin(era: str, name: str, expected: str | None) -> None:
    if expected is None:
        return
    if not (ROOT / ".git").exists():
        return
    commit = ALPHA9_COMMIT if era == "alpha9" else COMMITS[era]
    blob = _git_blob(commit, name)
    require(
        _sha256_bytes(blob) == expected,
        f"A9 historical git blob mismatch ({era}): {name}",
    )


def _check_entry(name: str, entry: dict[str, Any]) -> None:
    v13_files = _load_v13_lineage()
    if name in v13_files:
        v13_entry = v13_files[name]
        require(
            v13_entry.get("alpha9") == entry["current"],
            f"v1.3 lineage predecessor mismatch for A9 file: {name}",
        )
        _verify_git_pin("alpha9", name, v13_entry["alpha9"])
        _check_real(ROOT / name, v13_entry["current"], "live-v13")
        return
    _check_real(ROOT / name, entry["current"], "live")


def live_successor(name: str, a8_sha: str) -> str:
    """Return live v1.3/A9 digest for a file pinned by A8, failing closed on drift."""
    files = _load_lineage()
    v13_files = _load_v13_lineage()
    if name not in files:
        if name in v13_files:
            v13_entry = v13_files[name]
            require(v13_entry.get("alpha9") == a8_sha, f"wrong A9 predecessor: {name}")
            _verify_git_pin("alpha9", name, v13_entry["alpha9"])
            _check_real(ROOT / name, v13_entry["current"], "live-v13")
            return v13_entry["current"]
        return a8_sha
    entry = files[name]
    if entry.get("alpha8") is not None:
        require(entry["alpha8"] == a8_sha, f"wrong A8 predecessor: {name}")
        _verify_git_pin("alpha8", name, entry["alpha8"])
    _check_entry(name, entry)
    if name in v13_files:
        return v13_files[name]["current"]
    return entry["current"]


def _historical_era(path: Path, era: str) -> str:
    name = path.relative_to(ROOT).as_posix()
    files = _load_lineage()
    if name not in files:
        v13_files = _load_v13_lineage()
        if name in v13_files:
            v13_entry = v13_files[name]
            _check_real(ROOT / name, v13_entry["current"], "live-v13")
            _verify_git_pin("alpha9", name, v13_entry["alpha9"])
            return v13_entry["alpha9"]
        return digest(path)
    entry = files[name]
    expected = entry.get(era)
    if expected is None:
        return digest(path)
    _check_entry(name, entry)
    _verify_git_pin(era, name, expected)
    return expected


def historical_a6(path: Path) -> str:
    """Return verified A6 SHA-256 for a file modified in A9, else live digest."""
    return _historical_era(path, "alpha6")


def historical_a7(path: Path) -> str:
    """Return verified A7 SHA-256 for a file modified in A9, else live digest."""
    return _historical_era(path, "alpha7")


def historical_a8(path: Path) -> str:
    """Return verified A8 SHA-256 for a file modified in A9, else live digest."""
    return _historical_era(path, "alpha8")


def historical_a9(path: Path) -> str:
    """Return verified A9 SHA-256 for a file modified after A9, else live digest."""
    name = path.relative_to(ROOT).as_posix()
    v13_files = _load_v13_lineage()
    if name not in v13_files:
        return digest(path)
    entry = v13_files[name]
    expected = entry.get("alpha9")
    if expected is None:
        return digest(path)
    _check_real(ROOT / name, entry["current"], "live-v13")
    _verify_git_pin("alpha9", name, expected)
    return expected


def alpha2_package_path(name: str, path: Path) -> Path:
    """Return verified alpha.2 blob path for package members modified in A9 or v1.3."""
    files = _load_lineage()
    if name in files and files[name].get("alpha2") is not None:
        entry = files[name]
        expected = entry["alpha2"]
        _check_entry(name, entry)
    else:
        v13_files = _load_v13_lineage()
        if name not in v13_files or v13_files[name].get("alpha2") is None:
            return path
        v13_entry = v13_files[name]
        expected = v13_entry["alpha2"]
        _check_real(ROOT / name, v13_entry["current"], "live-v13")
        _verify_git_pin("alpha9", name, v13_entry["alpha9"])
    blob = _git_blob(COMMITS["alpha2"], name)
    require(_sha256_bytes(blob) == expected, f"alpha.2 git blob mismatch: {name}")
    out = ALPHA2_CACHE / name
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.is_symlink():
        raise ValueError(f"A9 historical cache path is symlink: {out}")
    if not out.is_file() or digest(out) != expected:
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, out)
    require(
        not out.is_symlink()
        and out.is_file()
        and out.resolve() == out
        and digest(out) == expected,
        f"A9 historical cache drift: {out}",
    )
    return out


def refresh_lineage(rel_paths: list[str]) -> dict[str, Any]:
    """Build source_lineage.json from immutable Git blobs and current workspace files."""
    files: dict[str, dict[str, Any]] = {}
    for rel in sorted(set(rel_paths)):
        live_path = ROOT / rel
        require(
            not live_path.is_symlink()
            and live_path.is_file()
            and live_path.resolve() == live_path
            and live_path.is_relative_to(ROOT),
            f"invalid lineage path: {rel}",
        )
        current_sha = digest(live_path)
        entry: dict[str, Any] = {"current": current_sha}
        any_diff = False
        for era, commit in COMMITS.items():
            proc = subprocess.run(
                ["git", "-C", str(ROOT), "cat-file", "blob", f"{commit}:{rel}"],
                check=False,
                capture_output=True,
            )
            if proc.returncode == 0:
                era_sha = _sha256_bytes(proc.stdout)
                entry[era] = era_sha
                if era_sha != current_sha:
                    any_diff = True
            else:
                entry[era] = None
        if any_diff:
            files[rel] = entry
    doc = {
        "schema": "quartz-a9-source-lineage-v1",
        "commits": COMMITS,
        "files": files,
    }
    LINEAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    LINEAGE_PATH.write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return doc


def refresh_v13_lineage(rel_paths: list[str]) -> dict[str, Any]:
    """Build v1.3 source_lineage_v13.json anchored to immutable ALPHA9_COMMIT."""
    files: dict[str, dict[str, Any]] = {}
    for rel in sorted(set(rel_paths)):
        live_path = ROOT / rel
        if not live_path.exists():
            continue
        require(
            not live_path.is_symlink()
            and live_path.is_file()
            and live_path.resolve() == live_path
            and live_path.is_relative_to(ROOT),
            f"invalid v1.3 lineage path: {rel}",
        )
        current_sha = digest(live_path)
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "blob", f"{ALPHA9_COMMIT}:{rel}"],
            check=False,
            capture_output=True,
        )
        if proc.returncode != 0:
            continue
        a9_sha = _sha256_bytes(proc.stdout)
        if a9_sha != current_sha:
            proc_a2 = subprocess.run(
                ["git", "-C", str(ROOT), "cat-file", "blob", f"{COMMITS['alpha2']}:{rel}"],
                check=False,
                capture_output=True,
            )
            a2_sha = _sha256_bytes(proc_a2.stdout) if proc_a2.returncode == 0 else None
            files[rel] = {"alpha2": a2_sha, "alpha9": a9_sha, "current": current_sha}
    doc = {
        "schema": "quartz-v13-source-lineage-v1",
        "base_commit": ALPHA9_COMMIT,
        "files": files,
    }
    V13_LINEAGE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = V13_LINEAGE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, V13_LINEAGE_PATH)
    return doc


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 2 and sys.argv[1] == "--refresh-v13":
        if len(sys.argv) > 2:
            targets = sys.argv[2:]
        else:
            proc = subprocess.run(
                ["git", "-C", str(ROOT), "diff", "--name-only", ALPHA9_COMMIT],
                check=True,
                capture_output=True,
                text=True,
            )
            targets = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        res = refresh_v13_lineage(targets)
        print(json.dumps({"v13_files": len(res["files"])}, sort_keys=True))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--refresh":
        if len(sys.argv) > 2:
            targets = sys.argv[2:]
        else:
            proc = subprocess.run(
                ["git", "-C", str(ROOT), "diff", "--name-only", COMMITS["alpha8"]],
                check=True,
                capture_output=True,
                text=True,
            )
            targets = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        res = refresh_lineage(targets)
        print(json.dumps({"files": len(res["files"])}, sort_keys=True))
    else:
        print(json.dumps(_load_lineage(), sort_keys=True))
