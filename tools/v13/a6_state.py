"""QUARTZ two-directory, single-writer journal for bounded experiments.

The independent backup receipt is the commit point. Data and both receipt
copies are immutable. Custody of these paths is trusted, not authenticated.
Use separate filesystems for a real backup. Keep the latest receipt outside
both directories to detect coordinated truncation with load(expected=...).
"""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _encode(record):
    raw = json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    _check(json.loads(raw) == record, "state must round-trip as JSON")
    return raw


def _fields(meta):
    _check(type(meta) is dict, "metadata")
    groups = []
    for name in ("train_ids", "eval_ids", "replay_ids", "pending_ids"):
        ids = meta.get(name, [])
        _check(
            type(ids) is list and all(type(i) is str and i.strip() for i in ids), name
        )
        _check(len(ids) == len(set(ids)), "duplicate " + name)
        groups.append(ids)
    train, test, replay, pending = map(set, groups)
    _check(not train & test, "evaluation leak")
    _check(replay <= train, "unknown replay id")
    _check(not pending & (train | test), "committed job is still pending")
    return train | test | pending


def _validate(data, prev):
    _check(
        type(data) is dict
        and data.keys()
        == {
            "schema",
            "seq",
            "previous",
            "generation",
            "metadata",
            "opponent_allowed",
            "files",
        },
        "journal format",
    )
    _check(data["schema"] == "quartz.state.1", "schema")
    gen = data["generation"]
    _check(type(gen) is int and type(data["seq"]) is int, "generation and sequence")
    _check(type(data["opponent_allowed"]) is bool, "opponent flag")
    meta = data["metadata"]
    live = _fields(meta)
    if prev is None:
        _check(gen == data["seq"] == 0 and data["previous"] is None, "genesis")
    else:
        _check(gen in (prev["generation"], prev["generation"] + 1), "generation gap")
        _check(
            data["seq"] == prev["seq"] + 1 and data["previous"] == prev["receipt"],
            "stale predecessor",
        )
        _check(
            prev["opponent_allowed"] or not data["opponent_allowed"],
            "irreversible cutoff",
        )
        for field in ("train_ids", "eval_ids"):
            prior = prev["metadata"].get(field, [])
            _check(
                meta.get(field, [])[: len(prior)] == prior, "history reordered or lost"
            )
        _check(set(prev["metadata"].get("pending_ids", [])) <= live, "lost job")
    files = data["files"]
    _check(type(files) is dict, "files")
    for key, value in files.items():
        _check(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", key), "invalid file key")
        _check(
            type(value) is str and re.fullmatch("[0-9a-f]{64}", value),
            "artifact digest",
        )


def _digest(path):
    _check(not path.is_symlink() and path.is_file(), "not regular file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fsync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(dest, *, raw=None, source=None):
    with NamedTemporaryFile(prefix=".pending-", dir=dest.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            if raw is None:
                with source.open("rb") as src:
                    shutil.copyfileobj(src, f)
            else:
                f.write(raw)
            f.flush()
            os.fsync(f.fileno())
            if raw is None:
                _point("staged_bytes")
                _check(_digest(tmp) == dest.name, "source changed during snapshot")
            os.link(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)
    _fsync(dest.parent)


@contextmanager
def _lock(root, backup):
    import fcntl
    from contextlib import ExitStack

    dirs = Path(root).resolve(), Path(backup).resolve()
    a, b = dirs
    _check(
        a != b and a not in b.parents and b not in a.parents, "distinct stores required"
    )
    with ExitStack() as stack:
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            _check(not (d / ".lock").is_symlink(), "linked lock")
        _check(not a.samefile(b), "distinct stores required")
        for d in sorted(dirs):
            lock = stack.enter_context((d / ".lock").open("ab"))
            _check(os.fstat(lock.fileno()).st_nlink == 1, "linked lock")
            fcntl.flock(lock, fcntl.LOCK_EX)
            for child in ("objects", "receipts"):
                folder = d / child
                _check(not folder.is_symlink(), "linked store")
                folder.mkdir(exist_ok=True)
                for temp in folder.glob(".pending-*"):
                    temp.unlink()
                _fsync(folder)
            _fsync(d)
            _fsync(d.parent)
        yield dirs


def _point(name):
    """Injection site used only by the SIGKILL exercise."""


def _cutoff(dirs, first):
    """An irreversible marker survives loss of both tail receipt copies."""
    for d in reversed(dirs):
        path = d / "receipts" / "CUTOFF"
        _check(not path.is_symlink(), "linked cutoff")
        if first is None:
            _check(not path.exists(), "cutoff history truncated")
        else:
            if not path.exists():
                _publish(path, raw=first.encode())
            _check(path.read_bytes() == first.encode(), "cutoff damaged")


def _read(dirs):
    local, remote = (d / "receipts" for d in dirs)
    names = sorted(
        {p.name for d in (local, remote) for p in d.iterdir() if p.name != "CUTOFF"}
    )
    history = []
    degraded = False
    for n, name in enumerate(names):
        try:
            _check(name.startswith(f"{n:016d}-"), "missing or unexpected receipt")
            r, mirror = remote / name, local / name
            _check(not r.is_symlink() and not mirror.is_symlink(), "linked receipt")
            raw = r.read_bytes()
            record = json.loads(raw)
            _check(_encode(record) == raw, "noncanonical receipt")
            _validate(record, history[-1] if history else None)
            checksum = hashlib.sha256(raw).hexdigest()
            _check(name == f"{n:016d}-{checksum}.json", "receipt damaged")
            if not mirror.exists() and n == len(names) - 1:
                # Backup-first publication interrupted before local mirror.
                _publish(mirror, raw=raw)
            _check(mirror.read_bytes() == raw, "receipt mismatch")
            history.append(dict(**record, receipt=checksum))
        except (OSError, TypeError, ValueError):
            degraded = True
            break

    if not degraded:
        try:
            first = next(
                (
                    record["receipt"]
                    for record in history
                    if not record["opponent_allowed"]
                ),
                None,
            )
            _cutoff(dirs, first)
        except (OSError, ValueError):
            degraded = True
    for head in reversed(history):
        paths = {}
        try:
            for key, digest in head["files"].items():
                first, second = (d / "objects" / digest for d in dirs)
                _check(_digest(second) == digest, "backup object damaged")
                try:
                    _check(_digest(first) == digest, "local object damaged")
                except (OSError, ValueError):
                    degraded = True
                    first = second
                paths[key] = first
        except (OSError, ValueError):
            degraded = True
            continue
        return {
            **head,
            "files": paths,
            "degraded": degraded,
            "opponent_allowed": head["opponent_allowed"] and not degraded,
        }
    _check(not degraded, "no verified snapshot")
    return None


def load(root, backup, *, expected=None):
    """Return verified latest state. A degraded result is read-only."""
    with _lock(root, backup) as dirs:
        state = _read(dirs)
        if expected is not None:
            _check(state and state["receipt"] == expected, "unexpected restore receipt")
        return state


def save(root, backup, *, generation, metadata, files, opponent_allowed, previous=None):
    """Snapshot all file inputs, then commit the receipt to both stores.

    Reuse unchanged artifacts by SHA-256. The caller supplies complete
    checkpoints and immutable source files. Never consume untrusted pickle.
    """
    with _lock(root, backup) as dirs:
        prev = _read(dirs)
        _check(not prev or not prev["degraded"], "read-only degraded store")
        _check(type(files) is dict, "files")
        members = {k: _digest(Path(v)) for k, v in files.items()}
        data = dict(
            schema="quartz.state.1",
            seq=prev["seq"] + 1 if prev else 0,
            generation=generation,
            previous=previous,
            metadata=metadata,
            files=members,
            opponent_allowed=opponent_allowed,
        )
        _validate(data, prev)
        raw = _encode(data)
        _point("before_save")
        for i, d in enumerate(dirs):
            for key, digest in members.items():
                dst = d / "objects" / digest
                if not dst.exists():
                    _publish(dst, source=Path(files[key]))
                _check(_digest(dst) == digest, "bad artifact")
            _point("local_data" if i == 0 else "backup_data")
        filename = f"{data['seq']:016d}-{hashlib.sha256(raw).hexdigest()}.json"
        for i, d in enumerate(reversed(dirs)):
            _publish(d / "receipts" / filename, raw=raw)
            _point("committed" if i == 0 else "mirrored")
        token = hashlib.sha256(raw).hexdigest()
        if not opponent_allowed and (prev is None or prev["opponent_allowed"]):
            _cutoff(dirs, token)
        return token
