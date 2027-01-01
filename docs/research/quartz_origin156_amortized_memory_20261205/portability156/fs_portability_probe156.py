#!/usr/bin/env python3
"""One fresh, owned filesystem capability probe; never opens research backups."""

import ctypes
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import time
import traceback
import uuid


BASE = Path("/mnt/extdrive/QuartzResearch/quartz_origin156_fs_probe_20261205")
OPS = Path("/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205")
SOURCE = OPS / "fs_portability_probe156.py"
RECEIPT = OPS / "FS_PORTABILITY_PROBE156.json"


def need(value, message):
    if not value:
        raise AssertionError(message)


def present(path):
    return os.path.lexists(path)


def stamp(path):
    s = os.lstat(path)
    return dict(
        path=str(path),
        device=s.st_dev,
        inode=s.st_ino,
        bytes=s.st_size,
        mode=stat.S_IMODE(s.st_mode),
        nlink=s.st_nlink,
        mtime_ns=s.st_mtime_ns,
        ctime_ns=s.st_ctime_ns,
    )


def directory(path):
    s = os.lstat(path)
    need(
        stat.S_ISDIR(s.st_mode) and path.resolve() == path,
        "non-exact real directory: " + str(path),
    )
    return stamp(path)


def digest(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        need(stat.S_ISREG(os.fstat(fd).st_mode), "not regular file: " + str(path))
        h = hashlib.sha256()
        while True:
            block = os.read(fd, 65536)
            if not block:
                return h.hexdigest()
            h.update(block)
    finally:
        os.close(fd)


def create(path, raw):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as out:
            out.write(raw)
            out.flush()
            os.fsync(fd)
    finally:
        os.close(fd)
    need(
        digest(path) == hashlib.sha256(raw).hexdigest(), "created file readback differs"
    )


def dir_fsync(path):
    before = directory(path)
    started = time.perf_counter()
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        opened = os.fstat(fd)
        need(
            (opened.st_dev, opened.st_ino) == (before["device"], before["inode"]),
            "opened directory differs",
        )
        os.fsync(fd)
    finally:
        os.close(fd)
    return dict(
        path=str(path), supported=True, elapsed_wall_s=time.perf_counter() - started
    )


def rename_no_replace(source, target):
    libc = ctypes.CDLL(None, use_errno=True)
    if not hasattr(libc, "renameat2"):
        raise OSError(errno.ENOSYS, "libc renameat2 unavailable")
    call = libc.renameat2
    call.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    call.restype = ctypes.c_int
    ctypes.set_errno(0)
    if call(-100, os.fsencode(source), -100, os.fsencode(target), 1) != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number))


def run():
    started = time.perf_counter()
    receipt = dict(
        schema="origin156_owned_filesystem_portability_probe/v1",
        pid=os.getpid(),
        start_unix_ns=time.time_ns(),
        scientific_trial=False,
        production_files_opened=False,
        mutations_scope="one newly created attempt, this source, and one mainOPS receipt",
        steps=[],
        directory_fsync=[],
        completed=False,
    )
    attempt = None
    source_stamp = None
    code = 1
    try:
        directory(OPS)
        directory(BASE.parent)
        need(
            Path(__file__).absolute() == SOURCE,
            "must execute preserved exact mainOPS source",
        )
        need(not present(RECEIPT), "mainOPS receipt already exists; refuse")
        source_stamp = stamp(SOURCE)
        need(
            source_stamp["nlink"] == 1 and stat.S_ISREG(os.lstat(SOURCE).st_mode),
            "source identity differs",
        )
        receipt["source"] = dict(**source_stamp, sha256=digest(SOURCE))
        if not present(BASE):
            os.mkdir(BASE, 0o700)
        receipt["base"] = directory(BASE)
        attempt = BASE / ("attempt-" + str(time.time_ns()) + "-" + uuid.uuid4().hex)
        os.mkdir(attempt, 0o700)  # Exclusive creation; no existing attempt is reused.
        source_dir, target_dir = attempt / "source", attempt / "target"
        os.mkdir(source_dir, 0o700)
        os.mkdir(target_dir, 0o700)
        receipt["attempt"] = str(attempt)
        receipt["receipt_paths"] = [
            str(attempt / "FS_PORTABILITY_PROBE156.json"),
            str(RECEIPT),
        ]
        v = os.statvfs(attempt)
        receipt["read_only_metadata"] = dict(
            uname=list(os.uname()),
            uid=os.getuid(),
            source_directory=directory(source_dir),
            target_directory=directory(target_dir),
            statvfs=dict(
                block_size=v.f_bsize,
                fragment_size=v.f_frsize,
                blocks=v.f_blocks,
                available_blocks=v.f_bavail,
                flags=v.f_flag,
                name_max=v.f_namemax,
            ),
        )
        print(
            json.dumps(
                dict(
                    event="probe_started",
                    pid=os.getpid(),
                    source_sha256=receipt["source"]["sha256"],
                    attempt=str(attempt),
                )
            ),
            flush=True,
        )

        raw = b"Origin156 owned filesystem portability fixture\n"
        raw_sha = hashlib.sha256(raw).hexdigest()
        rename_source, rename_target = (
            source_dir / "rename.bin",
            target_dir / "rename.bin",
        )
        create(rename_source, raw)
        need(not present(rename_target), "rename target preexists; refuse")
        before = stamp(rename_source)
        step = dict(
            operation="renameat2_RENAME_NOREPLACE",
            source_before=before,
            target_absent_before=True,
        )
        receipt["steps"].append(step)
        mark = time.perf_counter()
        try:
            rename_no_replace(rename_source, rename_target)
        except OSError as exc:
            step.update(
                supported=False,
                errno=exc.errno,
                errno_name=errno.errorcode.get(exc.errno),
                error=str(exc),
            )
            need(
                stamp(rename_source) == before
                and digest(rename_source) == raw_sha
                and not present(rename_target),
                "failed rename changed own fixture",
            )
            step["failed_call_preserved_source_and_absent_target"] = True
        else:
            after = stamp(rename_target)
            need(
                not present(rename_source)
                and (after["device"], after["inode"])
                == (before["device"], before["inode"])
                and digest(rename_target) == raw_sha,
                "successful rename identity differs",
            )
            step.update(supported=True, errno=0, target_after=after)
        step["elapsed_wall_s"] = time.perf_counter() - mark

        link_source, link_target = source_dir / "link.bin", target_dir / "link.bin"
        create(link_source, raw)
        need(not present(link_target), "hardlink target preexists; refuse")
        before = stamp(link_source)
        need(before["nlink"] == 1, "fresh source nlink is not one")
        mark = time.perf_counter()
        os.link(link_source, link_target, follow_symlinks=False)
        a, b = stamp(link_source), stamp(link_target)
        need(
            (a["device"], a["inode"])
            == (b["device"], b["inode"])
            == (before["device"], before["inode"])
            and a["nlink"] == b["nlink"] == 2
            and digest(link_target) == raw_sha,
            "hardlink identity/count differs",
        )
        receipt["steps"].append(
            dict(
                operation="exclusive_hardlink_creation",
                supported=True,
                source_before=before,
                source_after=a,
                target_after=b,
                elapsed_wall_s=time.perf_counter() - mark,
            )
        )

        collision_source = source_dir / "collision.bin"
        collision_raw = (
            b"Different owned collision payload; must never replace target\n"
        )
        create(collision_source, collision_raw)
        collision_before, target_before = stamp(collision_source), stamp(link_target)
        mark = time.perf_counter()
        try:
            os.link(collision_source, link_target, follow_symlinks=False)
        except OSError as exc:
            need(
                exc.errno == errno.EEXIST,
                "existing hardlink target did not produce EEXIST",
            )
            need(
                stamp(collision_source) == collision_before
                and stamp(link_target) == target_before
                and digest(link_target) == raw_sha
                and digest(collision_source)
                == hashlib.sha256(collision_raw).hexdigest(),
                "EEXIST collision changed owned files",
            )
            receipt["steps"].append(
                dict(
                    operation="hardlink_owned_target_collision",
                    errno=exc.errno,
                    errno_name="EEXIST",
                    no_overwrite_verified=True,
                    elapsed_wall_s=time.perf_counter() - mark,
                )
            )
        else:
            raise AssertionError("hardlink unexpectedly replaced existing owned target")

        # Durable destination directory entry is checked before the only fixture unlink.
        receipt["directory_fsync"].append(
            dict(phase="before_source_unlink", **dir_fsync(target_dir))
        )
        need(
            stamp(link_source) == a and stamp(link_target) == b,
            "linked fixture changed before own unlink",
        )
        os.unlink(
            link_source
        )  # Only this newly-created, explicitly identified fixture source.
        remaining = stamp(link_target)
        need(
            not present(link_source)
            and remaining["nlink"] == 1
            and (remaining["device"], remaining["inode"]) == (a["device"], a["inode"])
            and digest(link_target) == raw_sha,
            "unlink own source did not preserve singleton target",
        )
        receipt["steps"].append(
            dict(
                operation="unlink_owned_source_only",
                source_absent=True,
                remaining_target=remaining,
                remaining_sha256=raw_sha,
            )
        )
        receipt["directory_fsync"].append(
            dict(phase="after_source_unlink", **dir_fsync(source_dir))
        )
        receipt["directory_fsync"].append(
            dict(phase="after_source_unlink", **dir_fsync(target_dir))
        )
        for path in (attempt, BASE, BASE.parent):
            receipt["directory_fsync"].append(
                dict(phase="new_fixture_ancestry", **dir_fsync(path))
            )
        need(
            stamp(SOURCE) == source_stamp
            and digest(SOURCE) == receipt["source"]["sha256"],
            "probe source changed",
        )
        receipt.update(
            completed=True,
            status="capabilities_observed_in_fresh_owned_fixture",
            hardlink_exclusive_identity_unlink_and_parent_fsync_verified=True,
        )
        code = 0
    except BaseException as exc:
        receipt.update(
            status="failed_preserve_owned_fixture",
            error=repr(exc),
            traceback=traceback.format_exc(),
        )

    receipt.update(
        end_unix_ns=time.time_ns(),
        elapsed_wall_s=time.perf_counter() - started,
        probe_exit_code=code,
        fixture_preserved=True,
    )
    raw = (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    writes, failures = [], []
    # Never overwrite even a partial earlier receipt. File and parent fsync are checked.
    destinations = (
        [attempt / "FS_PORTABILITY_PROBE156.json"] if attempt is not None else []
    ) + [RECEIPT]
    for path in destinations:
        try:
            create(path, raw)
            barrier = dir_fsync(path.parent)
            writes.append(
                dict(
                    path=str(path),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    bytes=len(raw),
                    parent_fsync=barrier,
                )
            )
        except BaseException as exc:
            failures.append(dict(path=str(path), error=repr(exc)))
    if failures:
        code = 1
    print(
        json.dumps(
            dict(
                event="probe_finished",
                pid=os.getpid(),
                exit_code=code,
                result=receipt,
                receipt_writes=writes,
                receipt_failures=failures,
            ),
            sort_keys=True,
        ),
        flush=True,
    )
    return code


if __name__ == "__main__":
    sys.exit(run())
