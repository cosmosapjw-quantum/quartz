"""QUARTZ v1.3 C02 Runtime Environment, Resource Lease, HMAC Seed Splitter & Resume Control."""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import json
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

MIN_FREE_EXT_BYTES = 20 * 10**9
MIN_FREE_ROOT_BYTES = 40 * 10**9


class LeaseError(RuntimeError):
    pass


def derive_seed(namespace_key: str, domain: str, index: int = 0) -> int:
    """Deterministic disjoint 31-bit non-negative seed via HMAC-SHA256."""
    mac = hmac.new(
        namespace_key.encode("utf-8"),
        f"{domain}/{index}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return int.from_bytes(mac[:4], "big") & 0x3FFFFFFF


def check_disk_budget(
    path: Path, projected_peak_bytes: int, min_free_bytes: int
) -> dict[str, Any]:
    usage = shutil.disk_usage(path)
    projected = usage.free - projected_peak_bytes
    ok = projected >= min_free_bytes
    return {
        "path": str(path),
        "free_bytes": usage.free,
        "projected_peak_bytes": projected_peak_bytes,
        "projected_free_bytes": projected,
        "min_free_bytes": min_free_bytes,
        "admitted": ok,
    }


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextmanager
def run_lease(lock_dir: Path, run_id: str, node: str) -> Iterator[Path]:
    """Exclusive PID-verified flock lease preventing duplicate execution or promotion."""
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_file = lock_dir / f"{node}.lease"
    meta_file = lock_dir / f"{node}.lease.json"
    fd = os.open(lock_file, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            owner = meta_file.read_text() if meta_file.exists() else "unknown"
            raise LeaseError(f"node {node} already leased: {owner}") from exc
        if meta_file.exists():
            try:
                old = json.loads(meta_file.read_text())
                old_pid = int(old.get("pid", -1))
                if old_pid != os.getpid() and _pid_alive(old_pid) and old.get("active"):
                    raise LeaseError(f"stale active lease held by live PID {old_pid}")
            except (ValueError, json.JSONDecodeError):
                pass
        meta = {
            "run_id": run_id,
            "node": node,
            "pid": os.getpid(),
            "active": True,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        tmp = meta_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, meta_file)
        yield meta_file
    finally:
        try:
            if meta_file.exists():
                cur = json.loads(meta_file.read_text())
                if cur.get("pid") == os.getpid():
                    cur["active"] = False
                    cur["released_utc"] = time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    )
                    meta_file.write_text(
                        json.dumps(cur, indent=2) + "\n", encoding="utf-8"
                    )
        except Exception:
            pass
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> str:
    """Write checkpoint JSON atomically with embedded payload SHA-256."""
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(body).hexdigest()
    wrapper = json.dumps({"sha256": digest, "payload": payload}, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(wrapper.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return digest


def load_checkpoint_verified(path: Path) -> dict[str, Any]:
    """Load checkpoint and reject any corruption, truncation, or hash mismatch."""
    raw = path.read_text(encoding="utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict) or "sha256" not in obj or "payload" not in obj:
        raise ValueError(f"malformed checkpoint: {path}")
    body = json.dumps(obj["payload"], sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    actual = hashlib.sha256(body).hexdigest()
    if actual != obj["sha256"]:
        raise ValueError(
            f"checkpoint hash mismatch: expected {obj['sha256']} got {actual}"
        )
    return obj["payload"]


def verify_external_ack(ack_path: Path, journal_path: Path) -> dict[str, Any]:
    """Verify journal tail hash matches independently anchored external ACK file."""
    ack = json.loads(ack_path.read_text(encoding="utf-8"))
    raw = journal_path.read_bytes()
    if not raw or not raw.endswith(b"\n") or b"\r" in raw:
        raise ValueError("journal missing trailing LF or contains CR")
    last_line = raw.splitlines()[-1]
    actual_tip = hashlib.sha256(last_line).hexdigest()
    if actual_tip != ack.get("tip"):
        raise ValueError(f"journal tip {actual_tip} != external ACK {ack.get('tip')}")
    return ack
