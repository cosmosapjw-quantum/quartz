"""Owned no-overwrite staging, without rename or hardlinks.

H supplies the unchanged stamp/stable_sha/need/CHUNK/HOT/EXTERNAL interface.
The caller binds exact authorized plan rows and excludes concurrent writers.
emit(kind, payload) MUST durably append the payload before returning. Failures
never remove a destination or retry; PortableStageError.receipt records facts.
Direct copies require the caller's later filesystem/directory barrier and full
readback. Only the fixed-size owned interrupted partial gets durable copy/unlink.
"""

import copy
import hashlib
import os
from pathlib import Path
import stat

OWNED_PARTIAL_BYTES = 3_242_596


class PortableStageError(RuntimeError):
    def __init__(self, receipt):
        self.receipt = copy.deepcopy(receipt)
        super().__init__(receipt["status"] + ": " + receipt["error"])


def _emit(emit, kind, value):
    emit(kind, copy.deepcopy(value))


def _directory(H, path):
    s = path.lstat()
    H.need(
        stat.S_ISDIR(s.st_mode) and path.resolve() == path,
        "directory must be real and exact: " + str(path),
    )
    return dict(path=str(path), device=s.st_dev, inode=s.st_ino)


def _open_directory(H, path):
    before = _directory(H, path)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        s = os.fstat(fd)
        H.need(
            (s.st_dev, s.st_ino) == (before["device"], before["inode"]),
            "opened parent differs",
        )
    except BaseException:
        os.close(fd)
        raise
    return fd, before


def _ancestors(H, path):
    root = Path(H.EXTERNAL)
    H.need(
        path.is_relative_to(root), "destination ancestry outside declared external root"
    )
    out = []
    while True:
        out.append(path)
        if path == root:
            return out
        path = path.parent


def _parents(H, destination):
    paths = _ancestors(H, destination.parent)
    root_device = _directory(H, Path(H.EXTERNAL))["device"]
    for path in reversed(paths):
        try:
            path.mkdir()
        except FileExistsError:
            pass
        H.need(
            _directory(H, path)["device"] == root_device,
            "destination ancestry crosses device",
        )
    return paths


def _sync_directory(H, path):
    fd, before = _open_directory(H, path)
    try:
        os.fsync(fd)
        H.need(
            _directory(H, path) == before, "directory changed during synchronization"
        )
    finally:
        os.close(fd)


def _fd_matches(H, fd, expected):
    s = os.fstat(fd)
    actual = (
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mode,
        s.st_mtime_ns,
        s.st_ctime_ns,
        s.st_nlink,
    )
    wanted = tuple(
        expected[k]
        for k in ("device", "inode", "bytes", "mode", "mtime_ns", "ctime_ns", "nlink")
    )
    H.need(
        stat.S_ISREG(s.st_mode) and actual == wanted,
        "opened regular source identity differs",
    )


def _paths(H, source, destination, expected_sha256, source_stat, *, quarantine):
    source, destination = Path(source), Path(destination)
    H.need(
        source.is_absolute()
        and destination.is_absolute()
        and ".." not in source.parts
        and ".." not in destination.parts,
        "absolute canonical paths required",
    )
    H.need(
        isinstance(expected_sha256, str)
        and len(expected_sha256) == 64
        and all(c in "0123456789abcdef" for c in expected_sha256),
        "expected SHA256 required",
    )
    H.need(
        destination.is_relative_to(Path(H.EXTERNAL)) and source != destination,
        "destination outside owned external root",
    )
    if quarantine:
        H.need(
            source == Path(H.EXTERNAL) / "objects" / (expected_sha256 + ".partial")
            and destination.name == source.name
            and source_stat["bytes"] == OWNED_PARTIAL_BYTES,
            "quarantine requires the declared 3242596-byte partial and exact digest basename",
        )
    else:
        H.need(
            source.is_relative_to(Path(H.HOT))
            and destination == Path(H.EXTERNAL) / source.relative_to(Path(H.HOT)),
            "direct stage must preserve exact HOT-relative destination",
        )
    _directory(H, source.parent)
    H.need(
        H.stamp(source) == source_stat and source_stat["nlink"] == 1,
        "source snapshot changed or is not singly linked",
    )
    return source, destination


def _observe(H, path):
    result = {"exists": os.path.lexists(path)}
    if result["exists"]:
        try:
            result["stat"] = H.stamp(path)
        except BaseException as error:
            result["stat_error"] = repr(error)
    return result


def _failure(H, receipt, error, emit):
    receipt["error"] = repr(error)
    receipt["original_exception_type"] = type(error).__name__
    receipt["observed_source"] = _observe(H, Path(receipt["source"]))
    receipt["observed_destination"] = _observe(H, Path(receipt["destination"]))
    if receipt.get("source_unlinked"):
        receipt["status"] = "failed_after_source_unlink_destination_preserved"
    elif not receipt["observed_source"]["exists"]:
        receipt["status"] = "failed_source_absent_unlink_completion_unconfirmed"
    else:
        receipt["status"] = "failed_source_present_destination_if_any_preserved"
    try:
        _emit(emit, "portable_operation_failed", receipt)
    except BaseException as journal_error:
        receipt["failure_journal_error"] = repr(journal_error)
    raise PortableStageError(receipt) from error


def _copy_stream(H, source, destination, expected_sha256, source_stat, receipt):
    parents = _parents(H, destination)
    receipt["touched_directories"] = [str(p) for p in parents]
    dfd, directory_before = _open_directory(H, destination.parent)
    source_fd = destination_fd = None
    try:
        source_fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
        _fd_matches(H, source_fd, source_stat)
        destination_fd = os.open(
            destination.name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=dfd,
        )
        receipt["destination_created"] = True
        created = os.fstat(destination_fd)
        receipt["created_destination_inode"] = dict(
            device=created.st_dev, inode=created.st_ino
        )
        H.need(
            created.st_nlink == 1
            and stat.S_ISREG(created.st_mode)
            and (created.st_dev, created.st_ino)
            != (source_stat["device"], source_stat["inode"]),
            "destination is not an independent new file",
        )
        digest = hashlib.sha256()
        total = 0
        while True:
            block = os.read(source_fd, H.CHUNK)
            if not block:
                break
            digest.update(block)
            total += len(block)
            remaining = memoryview(block)
            while remaining:
                written = os.write(destination_fd, remaining)
                H.need(written > 0, "zero-byte destination write")
                remaining = remaining[written:]
        H.need(
            total == source_stat["bytes"] and digest.hexdigest() == expected_sha256,
            "source stream SHA/size differs",
        )
        _fd_matches(H, source_fd, source_stat)
        H.need(
            H.stamp(source) == source_stat
            and _directory(H, destination.parent) == directory_before,
            "source or destination parent changed during copy",
        )
        finished = os.fstat(destination_fd)
        H.need(
            finished.st_size == total
            and finished.st_nlink == 1
            and (finished.st_dev, finished.st_ino) == (created.st_dev, created.st_ino),
            "created destination identity changed",
        )
    finally:
        if destination_fd is not None:
            os.close(destination_fd)
        if source_fd is not None:
            os.close(source_fd)
        os.close(dfd)
    after = H.stamp(destination)
    H.need(
        after["bytes"] == source_stat["bytes"]
        and after["nlink"] == 1
        and (after["device"], after["inode"]) == (created.st_dev, created.st_ino),
        "closed destination differs",
    )
    receipt.update(destination_stat=after, independent_copy=True, inode_preserved=False)


def stage_direct(H, source, destination, expected_sha256, source_stat, *, emit):
    """Exclusive final-name copy; no fsync here. Caller must barrier+readback."""
    receipt = dict(
        operation="exclusive_direct_stage",
        source=str(source),
        destination=str(destination),
        sha256=expected_sha256,
        bytes=source_stat["bytes"],
        source_stat=copy.deepcopy(source_stat),
        destination_created=False,
        source_unlinked=False,
        file_fsync_performed=False,
        global_barrier_required=True,
        status="direct_copy_intent",
    )
    try:
        source, destination = _paths(
            H, source, destination, expected_sha256, source_stat, quarantine=False
        )
        _emit(emit, "portable_direct_copy_intent", receipt)
        _copy_stream(H, source, destination, expected_sha256, source_stat, receipt)
        receipt["status"] = "copy_stream_verified_pending_global_barrier"
        _emit(emit, "portable_direct_copy_closed_pending_barrier", receipt)
        return receipt
    except BaseException as error:
        _failure(H, receipt, error, emit)


def quarantine_owned_partial(
    H, source, destination, expected_sha256, source_stat, *, emit
):
    """Durable independent copy, then exact source unlink. No rename/hardlink."""
    receipt = dict(
        operation="owned_partial_independent_quarantine",
        source=str(source),
        destination=str(destination),
        sha256=expected_sha256,
        bytes=source_stat["bytes"],
        before=copy.deepcopy(source_stat),
        destination_created=False,
        source_unlinked=False,
        destination_durable=False,
        source_parent_synced_after_unlink=False,
        status="quarantine_copy_intent",
    )
    source_parent_fd = source_fd = destination_fd = None
    try:
        source, destination = _paths(
            H, source, destination, expected_sha256, source_stat, quarantine=True
        )
        _emit(emit, "portable_quarantine_copy_intent", receipt)
        _copy_stream(H, source, destination, expected_sha256, source_stat, receipt)
        destination_fd = os.open(destination, os.O_RDWR | os.O_NOFOLLOW)
        opened = os.fstat(destination_fd)
        created = receipt["created_destination_inode"]
        H.need(
            (opened.st_dev, opened.st_ino) == (created["device"], created["inode"]),
            "quarantine destination replaced",
        )
        os.fsync(destination_fd)
        receipt["file_fsync_performed"] = True
        os.close(destination_fd)
        destination_fd = None
        for parent in _ancestors(H, destination.parent):
            _sync_directory(H, parent)
        digest, after = H.stable_sha(destination)
        H.need(
            digest == expected_sha256
            and after["bytes"] == source_stat["bytes"]
            and after["nlink"] == 1
            and (after["device"], after["inode"])
            == (created["device"], created["inode"]),
            "durable quarantine readback differs",
        )
        receipt.update(destination_durable=True, after=after)
        source_parent_fd, parent_before = _open_directory(H, source.parent)
        source_fd = os.open(
            source.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=source_parent_fd
        )
        _fd_matches(H, source_fd, source_stat)
        H.need(
            H.stamp(source) == source_stat and H.stamp(destination) == after,
            "source or durable quarantine changed",
        )
        receipt["source_parent_identity"] = parent_before
        _emit(emit, "portable_quarantine_before_unlink", receipt)
        H.need(
            _directory(H, source.parent) == parent_before
            and H.stamp(source) == source_stat
            and H.stamp(destination) == after,
            "identity changed at unlink boundary",
        )
        _fd_matches(H, source_fd, source_stat)
        os.unlink(source.name, dir_fd=source_parent_fd)
        receipt["source_unlinked"] = True
        _emit(emit, "portable_quarantine_source_unlinked", receipt)
        os.fsync(source_parent_fd)
        receipt["source_parent_synced_after_unlink"] = True
        H.need(
            not os.path.lexists(source) and H.stamp(destination) == after,
            "post-unlink state differs",
        )
        receipt["status"] = "quarantine_independent_copy_durable_source_unlinked"
        _emit(emit, "portable_quarantine_complete", receipt)
        return receipt
    except BaseException as error:
        _failure(H, receipt, error, emit)
    finally:
        for fd in (destination_fd, source_fd, source_parent_fd):
            if fd is not None:
                os.close(fd)
