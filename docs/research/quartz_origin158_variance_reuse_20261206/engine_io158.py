"""Origin158 complete compressed evidence and paid-process accounting."""

from __future__ import annotations

import ctypes
import datetime
import gzip
import hashlib
import json
import os
import resource
import shutil
import time
from pathlib import Path


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def write(path, value, *, immutable=False):
    path = Path(path)
    if immutable and path.exists():
        if read(path) != value:
            raise ValueError("immutable158 artifact changed: " + str(path))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    payload = (
        canonical(value) + b"\n"
        if path.suffix == ".gz"
        else (
            json.dumps(
                value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False
            )
            + "\n"
        ).encode()
    )
    with temporary.open("xb") as stream:
        if path.suffix == ".gz":
            with gzip.GzipFile(
                filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=6
            ) as packed:
                packed.write(payload)
        else:
            stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    if path.suffix == ".gz":
        with gzip.open(temporary, "rb") as stream:
            if (
                hashlib.sha256(stream.read()).hexdigest()
                != hashlib.sha256(payload).hexdigest()
            ):
                raise ValueError("gzip JSON independent readback failed")
    os.replace(temporary, path)
    return path


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()


def identity(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)


def seal(path):
    """Delete only the fully verified expanded duplicate of a closed file."""
    path = Path(path)
    target = Path(str(path) + ".gz")
    if not path.exists():
        if not target.exists():
            return None
        with gzip.open(target, "rb") as stream:
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        return dict(
            **identity(target),
            uncompressed_sha256=digest.hexdigest(),
            uncompressed_bytes=size,
            independent_readback=True,
        )
    before = path.stat()
    expected = sha(path)
    if not target.exists():
        temporary = target.with_name(target.name + ".partial")
        with path.open("rb") as source, temporary.open("xb") as destination:
            with gzip.GzipFile(
                filename="", fileobj=destination, mode="wb", mtime=0, compresslevel=6
            ) as packed:
                shutil.copyfileobj(source, packed, 1024 * 1024)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, target)
    with gzip.open(target, "rb") as stream:
        observed = hashlib.sha256()
        size = 0
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            observed.update(block)
            size += len(block)
    after = path.stat()
    if (
        (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
        or observed.hexdigest() != expected
        or size != before.st_size
    ):
        raise ValueError("closed log changed or gzip readback mismatch: " + str(path))
    record = dict(
        **identity(target),
        uncompressed_sha256=expected,
        uncompressed_bytes=size,
        independent_readback=True,
    )
    path.unlink()
    return record


def completed_record(path):
    path = Path(path)
    return path if path.exists() else Path(str(path) + ".gz")


def child_cpu_ns():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((usage.ru_utime + usage.ru_stime) * 1e9)


def process_cpu_ns(pid):
    function = ctypes.CDLL(None).clock_getcpuclockid
    function.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int))
    function.restype = ctypes.c_int
    clock = ctypes.c_int()
    error = function(int(pid), ctypes.byref(clock))
    if error:
        raise OSError(error, "clock_getcpuclockid", str(pid))
    return time.clock_gettime_ns(clock.value)


class BudgetExceeded(TimeoutError):
    def __init__(self, reason, snapshot):
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot


class WholeBudget:
    """Parent plus reaped and live child CPU; surviving-thread proxies excluded."""

    def __init__(self, cpu_ns=10_000_000_000, wall_seconds=60):
        self.limit = int(cpu_ns)
        self.wall_seconds = float(wall_seconds)
        self.cpu0 = time.process_time_ns()
        self.children0 = child_cpu_ns()
        self.wall0 = time.monotonic()
        self.processes = {}
        self.last = None
        self.stop = None

    @property
    def deadline(self):
        return self.wall0 + self.wall_seconds

    def watch(self, process):
        self.processes[process.pid] = process

    def snapshot(self):
        live = {}
        for pid, process in self.processes.items():
            # Native.close owns wait4 and its per-child usage. Popen.poll here
            # could reap an unexpectedly exited child and destroy that receipt.
            if process.returncode is None:
                live[str(pid)] = process_cpu_ns(pid)
        parent = time.process_time_ns() - self.cpu0
        children = child_cpu_ns() - self.children0
        whole = parent + children + sum(live.values())
        wall = time.monotonic() - self.wall0
        self.last = dict(
            runner_cpu_ns=parent,
            reaped_child_cpu_ns=children,
            live_child_cpu_ns=live,
            whole_cpu_ns=whole,
            wall_seconds=wall,
            cpu_limit_ns=self.limit,
            wall_limit_seconds=self.wall_seconds,
            cpu_overrun_ns=max(0, whole - self.limit),
            wall_overrun_seconds=max(0.0, wall - self.wall_seconds),
        )
        return self.last

    def check(self):
        value = self.snapshot()
        reason = (
            "whole_cpu_limit"
            if value["whole_cpu_ns"] >= self.limit
            else "wall_limit"
            if value["wall_seconds"] >= self.wall_seconds
            else None
        )
        if reason:
            self.stop = dict(reason=reason, snapshot=value)
            raise BudgetExceeded(reason, value)
        return value


def invocation(function, command, run, sources):
    start = time.time_ns()
    cpu0, child0, wall0 = time.process_time_ns(), child_cpu_ns(), time.perf_counter_ns()
    status, error = "completed", None
    try:
        return function()
    except BaseException as failure:
        status, error = (
            "failed",
            dict(type=type(failure).__name__, message=str(failure)),
        )
        raise
    finally:
        record = dict(
            schema="origin158_outer_invocation/v1",
            command=command,
            status=status,
            error=error,
            created_utc=utc(),
            sources=sources,
            runner_process_cpu_ns=time.process_time_ns() - cpu0,
            child_process_cpu_ns=child_cpu_ns() - child0,
            wall_ns=time.perf_counter_ns() - wall0,
            scope="after cleanup/export/compression; runner plus waited descendants; nested timers nonadditive",
            excluded_tail="this final small outer-cost receipt write",
        )
        record["allin_cpu_ns"] = (
            record["runner_process_cpu_ns"] + record["child_process_cpu_ns"]
        )
        write(
            Path(run) / "invocations158" / f"{start}-{os.getpid()}.json",
            record,
            immutable=True,
        )
