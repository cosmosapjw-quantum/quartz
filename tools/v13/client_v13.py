"""QUARTZ v1.3 C04 Persistent Server Client with Continuous Stderr Drain & Monotonic Watchdog.

Measures exact client RTT from immediately before stdin write (after JSON serialization)
to complete response line receipt using host CLOCK_MONOTONIC nanoseconds (`time.monotonic_ns()`).
Also separately records JSON serialization time, JSON parse time, and schedule jitter.
"""

from __future__ import annotations

import ctypes
import json
import os
import select
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any


class ServerTimeoutError(TimeoutError):
    pass


class ServerProtocolError(RuntimeError):
    pass


_LOCKED_BINARIES: dict[str, tuple[int, int]] = {}


def _mlock_binary_best_effort(bin_path: Path) -> None:
    """Pin mcts_demo executable pages (~30 MiB) in the Linux page cache once per process."""
    try:
        key = str(Path(bin_path).resolve())
        if key in _LOCKED_BINARIES:
            return
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        libc.mmap.restype = ctypes.c_void_p
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        fd = os.open(key, os.O_RDONLY)
        try:
            sz = os.fstat(fd).st_size
            if sz <= 0 or sz > 134217728:
                return
            ptr = libc.mmap(None, sz, 1, 1, fd, 0)  # PROT_READ=1, MAP_SHARED=1
        finally:
            os.close(fd)
        if ptr and ptr != ctypes.c_void_p(-1).value:
            if libc.mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(sz)) == 0:
                _LOCKED_BINARIES[key] = (int(ptr), int(sz))
    except Exception:
        pass


class PersistentServerV13:
    def __init__(
        self,
        bin_path: Path,
        env: dict[str, str] | None = None,
        *,
        stderr_cap_lines: int = 200,
    ):
        self.bin_path = Path(bin_path)
        _mlock_binary_best_effort(self.bin_path)
        e = dict(os.environ)
        e.setdefault("OMP_NUM_THREADS", "1")
        e.setdefault("RAYON_NUM_THREADS", "1")
        e.setdefault("QUARTZ_MLOCK_SERVER", "1")
        if env:
            e.update(env)
        self.proc = subprocess.Popen(
            [str(self.bin_path), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=e,
        )
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self._buf = bytearray()
        self._stderr_lines: deque[str] = deque(maxlen=stderr_cap_lines)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()
        self.poisoned = False
        self.seq = 0

    def _drain_stderr(self) -> None:
        assert self.proc.stderr
        try:
            for raw in iter(self.proc.stderr.readline, b""):
                self._stderr_lines.append(
                    raw.decode("utf-8", errors="replace").rstrip("\r\n")
                )
        except Exception:
            pass

    def recent_stderr(self) -> str:
        return "\n".join(self._stderr_lines)

    def _write_all_deadline(self, data: bytes, deadline_ns: int) -> None:
        assert self.proc.stdin
        fd = self.proc.stdin.fileno()
        view = memoryview(data)
        sent = 0
        while sent < len(data):
            rem_ns = deadline_ns - time.monotonic_ns()
            if rem_ns <= 0:
                self.poisoned = True
                raise ServerTimeoutError("client stdin write deadline exceeded")
            _, w, _ = select.select([], [fd], [], max(0.0001, rem_ns / 1e9))
            if not w:
                continue
            try:
                n = os.write(fd, view[sent:])
            except BrokenPipeError as exc:
                self.poisoned = True
                raise ServerProtocolError(
                    f"server stdin broken pipe: {self.recent_stderr()[-400:]}"
                ) from exc
            if n <= 0:
                self.poisoned = True
                raise ServerProtocolError("server stdin wrote 0 bytes")
            sent += n

    def _readline_deadline(self, deadline_ns: int) -> bytes:
        assert self.proc.stdout
        fd = self.proc.stdout.fileno()
        while True:
            idx = self._buf.find(b"\n")
            if idx != -1:
                line = bytes(self._buf[:idx])
                del self._buf[: idx + 1]
                return line
            rem_ns = deadline_ns - time.monotonic_ns()
            if rem_ns <= 0:
                self.poisoned = True
                raise ServerTimeoutError("client stdout read deadline exceeded")
            r, _, _ = select.select([fd], [], [], max(0.0001, rem_ns / 1e9))
            if not r:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                self.poisoned = True
                raise ServerProtocolError(
                    f"server EOF rc={self.proc.poll()} stderr={self.recent_stderr()[-400:]}"
                )
            self._buf.extend(chunk)

    def send(
        self,
        obj: dict[str, Any],
        *,
        timeout_ms: float = 10_000.0,
        scheduled_ns: int | None = None,
        keep_wire: bool = False,
    ) -> dict[str, Any]:
        if self.poisoned:
            raise ServerProtocolError("server session is poisoned and must be replaced")
        self.seq += 1
        self.last_failed_wire = None
        t_ser0 = time.monotonic_ns()
        line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
        t_send = time.monotonic_ns()
        deadline_ns = t_send + int(timeout_ms * 1_000_000)
        try:
            self._write_all_deadline(line, deadline_ns)
            raw_resp = self._readline_deadline(deadline_ns)
        except Exception:
            if keep_wire:
                self.last_failed_wire = dict(
                    request=line.decode(),
                    seq=self.seq,
                    t_send_mono_ns=t_send,
                    t_error_mono_ns=time.monotonic_ns(),
                    rtt_ns="infinite",
                )
            self.poisoned = True
            self.kill()
            raise
        t_recv = time.monotonic_ns()
        resp = json.loads(raw_resp)
        t_parsed = time.monotonic_ns()
        return {
            "seq": self.seq,
            "response": resp,
            **(
                {"request_wire": line.decode(), "response_wire": raw_resp.decode()}
                if keep_wire
                else {}
            ),
            "rtt_ns": t_recv - t_send,
            "rtt_ms": (t_recv - t_send) / 1e6,
            "ser_ns": t_send - t_ser0,
            "parse_ns": t_parsed - t_recv,
            "e2e_ns": t_parsed - t_ser0,
            "t_send_mono_ns": t_send,
            "t_recv_mono_ns": t_recv,
            "schedule_jitter_ns": (t_send - scheduled_ns)
            if scheduled_ns is not None
            else 0,
        }

    def kill(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=2.0)
        except Exception:
            pass
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass

    def close(self, timeout_s: float = 5.0) -> tuple[int | None, str]:
        if not self.poisoned and self.proc.poll() is None:
            try:
                self._write_all_deadline(
                    b'{"cmd":"quit"}\n', time.monotonic_ns() + int(timeout_s * 1e9)
                )
            except Exception:
                pass
        if self.proc.stdin:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            rc = self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.kill()
            rc = self.proc.poll()
        self._stderr_thread.join(timeout=1.0)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                try:
                    stream.close()
                except OSError:
                    pass
        return rc, self.recent_stderr()
