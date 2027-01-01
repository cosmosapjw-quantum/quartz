"""QUARTZ v1.3 C04/D02 Persistent Unix GPU Worker (`QZ173B01`/`QZ173R01` + Legacy `QZ170`).

Key fixes over historical `worker174.py` / `worker170.py` (without modifying history files):
1. Hello handshake advertises `protocol: "QZ173"`, `conn_epoch`, `weights_digest`, `weights_sha256`.
   Client selects `QZ173B01` (v1.3 deadline+correlation frame) or legacy `QZ170B01` (single in-flight).
2. `QZ173B01` header (48 bytes):
   `<8s magic="QZ173B01", u32 total_bytes, u8 cmd, u8 lane_id, u16 n_items, u64 weights_digest,
     u64 conn_epoch, u64 call_seq, u64 deadline_mono_ns>`
   `QZ173R01` header (48 bytes):
   `<8s magic="QZ173R01", u32 total_bytes, u16 status, u16 n_items, u64 weights_digest,
     u64 conn_epoch, u64 call_seq, u64 input_order_hash>`
   `status`: bit 0 = has_timing_trailer (5*u64 = 40 bytes, NO 32-bit saturation!), bit 1 = expired_skipped.
3. Non-blocking per-peer bounded TX buffers with `selectors.EVENT_WRITE` — a slow peer CANNOT stall
   other peers or the event loop. Exceeding TX cap disconnects only that slow peer.
4. Checks `deadline_mono_ns` (same Linux `CLOCK_MONOTONIC` ns as Rust `clock_gettime(CLOCK_MONOTONIC)`)
   before dispatching GPU work; expired optional requests are skipped cleanly with `status |= 2`.
5. Accurate `t_enc_mid` recorded AFTER actual payload encoding.
6. Optional 64-bit trace callback / JSONL ring recording `(run, conn_epoch, call_seq, phase)` and
   asynchronous CUDA event timing (H2D, graph/forward, D2H) — disabled cleanly during timed runs.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import os
import re
import selectors
import signal
import socket
import struct
import subprocess as sp
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SRC = Path(__file__).resolve().parents[2]
for _sub in (
    "docs/research/quartz_origin173_prod_release_20261214",
    "docs/research/quartz_origin170_latency_20261213",
    "docs/research/quartz_origin169_option_20261212",
    "docs/research/quartz_origin168_switch_20261212",
):
    _p = SRC / _sub
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import common173  # noqa: E402,F401
from worker170 import (  # noqa: E402
    BIN_REQ_MAGIC,
    BIN_RESP_MAGIC,
    Worker170,
    encode_bin_response,
    parse_bin_request,
)
from worker173 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    load_checkpoint_file,
    make_worker173,
)

V13_REQ_MAGIC = b"QZ173B01"
V13_RESP_MAGIC = b"QZ173R01"
V13_HDR_FMT = "<8sIBBHQQQQ"  # 8+4+1+1+2+8+8+8+8 = 48 bytes
V13_RESP_HDR_FMT = "<8sIHHQQQQ"  # 8+4+2+2+8+8+8+8 = 48 bytes
V13_HDR_SIZE = 48
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_TX_BUF_BYTES = 8 * 1024 * 1024


def compute_input_order_hash(items: list[dict[str, Any]]) -> int:
    """Fast deterministic FNV-1a 64-bit hash over item count and legal move ordering."""
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    h = ((h ^ len(items)) * 0x100000001B3) & mask
    for it in items:
        leg = it["legal"]
        h = ((h ^ len(leg)) * 0x100000001B3) & mask
        for a in leg:
            h = ((h ^ (a & 0xFFFFFFFF)) * 0x100000001B3) & mask
    return h


def parse_v13_request(frame: bytes, expected_lane_id: int, plane_floats: int):
    (
        magic,
        total_bytes,
        cmd,
        lane_id,
        n_items,
        wdig,
        conn_epoch,
        call_seq,
        deadline_ns,
    ) = struct.unpack_from(V13_HDR_FMT, frame, 0)
    if magic != V13_REQ_MAGIC or total_bytes != len(frame):
        raise ValueError("bad QZ173B01 header")
    if cmd == 2:
        return cmd, wdig, conn_epoch, call_seq, deadline_ns, []
    if lane_id != expected_lane_id:
        raise ValueError(f"lane_id mismatch: got {lane_id} expected {expected_lane_id}")
    off = V13_HDR_SIZE
    items = []
    for _ in range(n_items):
        if off + 16 > total_bytes:
            raise ValueError("truncated QZ173B01 item header")
        player, _pad, ply, n_actions, p_len, l_len = struct.unpack_from(
            "<bBHIII", frame, off
        )
        off += 16
        if p_len != plane_floats:
            raise ValueError(f"planes length mismatch: {p_len} != {plane_floats}")
        l_bytes = 4 * l_len
        p_bytes = 4 * p_len
        if off + l_bytes + p_bytes > total_bytes:
            raise ValueError("truncated QZ173B01 item body")
        legal = list(struct.unpack_from(f"<{l_len}I", frame, off))
        off += l_bytes
        planes = np.frombuffer(frame, dtype="<f4", count=p_len, offset=off).copy()
        off += p_bytes
        items.append(
            {
                "player": int(player),
                "ply": int(ply),
                "n_actions": int(n_actions),
                "legal": legal,
                "planes": planes,
            }
        )
    if off != total_bytes:
        raise ValueError("trailing bytes in QZ173B01 request")
    return cmd, wdig, conn_epoch, call_seq, deadline_ns, items


def encode_v13_response(
    weights_key: int,
    conn_epoch: int,
    call_seq: int,
    order_hash: int,
    items: list[dict[str, Any]],
    vals_iter,
    timings_ns: list[int],
    *,
    skipped_expired: bool = False,
) -> bytes:
    body = bytearray()
    if not skipped_expired:
        for it in items:
            n_leg = len(it["legal"])
            if n_leg == 0:
                body.extend(struct.pack("<If", 0, 0.0))
                continue
            row = next(vals_iter)
            val = float(row[0])
            probs = np.asarray(row[1 : 1 + n_leg], dtype="<f4")
            body.extend(struct.pack("<If", n_leg, val))
            body.extend(probs.tobytes())
    status = 1 | (2 if skipped_expired else 0)
    # 5 x u64 (no 32-bit saturation!): [recv_ns, pack_ns, gpu_ns, encode_ns, queue_ns]
    body.extend(struct.pack("<5Q", *(max(0, int(x)) for x in timings_ns[:5])))
    total_bytes = V13_HDR_SIZE + len(body)
    hdr = struct.pack(
        V13_RESP_HDR_FMT,
        V13_RESP_MAGIC,
        total_bytes,
        status,
        0 if skipped_expired else len(items),
        weights_key,
        conn_epoch,
        call_seq,
        order_hash,
    )
    return hdr + bytes(body)


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _uid_vmlck_kib() -> tuple[int, int]:
    """Return (total_uid_vmlck_kib, self_vmlck_kib) from /proc/*/status."""
    my_uid = os.getuid()
    my_pid = str(os.getpid())
    tot = 0
    me = 0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        p = Path("/proc") / entry / "status"
        try:
            if p.stat().st_uid != my_uid:
                continue
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ln.startswith("VmLck:"):
                    kb = int(ln.split()[1])
                    tot += kb
                    if entry == my_pid:
                        me = kb
                    break
        except OSError:
            continue
    return tot, me


def munlockall_best_effort() -> None:
    """Release all mlocked pages in the current process (e.g. before spawning a dedicated worker)."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.munlockall.argtypes = []
        libc.munlockall.restype = ctypes.c_int
        libc.munlockall()
    except Exception:
        pass


def _mlock_mincore_runs(
    libc, lo: int, sz_b: int, rem_kb: int, *, bridge_gap_pages: int = 8
) -> int:
    """Lock only mincore-resident page runs (bridging small <=8-page gaps) within rem_kb."""
    page_sz = 4096
    npages = (sz_b + page_sz - 1) // page_sz
    if npages <= 0 or rem_kb <= 0:
        return 0
    vec = ctypes.create_string_buffer(npages)
    if libc.mincore(ctypes.c_void_p(lo), ctypes.c_size_t(sz_b), vec) != 0:
        return 0
    raw = vec.raw
    locked_kb = 0
    i = 0
    while i < npages and locked_kb < rem_kb:
        if not (raw[i] & 1):
            i += 1
            continue
        start = i
        end = i + 1
        while end < npages:
            if raw[end] & 1:
                end += 1
                continue
            # Look ahead up to bridge_gap_pages
            nxt = end + 1
            while nxt < npages and nxt <= end + bridge_gap_pages and not (raw[nxt] & 1):
                nxt += 1
            if nxt < npages and nxt <= end + bridge_gap_pages and (raw[nxt] & 1):
                end = nxt + 1
            else:
                break
        run_pages = end - start
        run_kb = run_pages * 4
        if locked_kb + run_kb > rem_kb:
            max_pages = (rem_kb - locked_kb) // 4
            if max_pages <= 0:
                break
            run_pages = max_pages
            run_kb = run_pages * 4
        if (
            libc.mlock(
                ctypes.c_void_p(lo + start * page_sz),
                ctypes.c_size_t(run_pages * page_sz),
            )
            == 0
        ):
            locked_kb += run_kb
        i = end
    return locked_kb


def mlock_resident_pages(
    max_lock_mib: int = 2050, *, include_files: bool = True
) -> int:
    """UID-headroom-aware mincore(2)-guided mlock:
    - Pass 1: lock resident runs of ALL private/anon/writable VMAs (sparse or dense).
    - Pass 2 (only if include_files=True): lock executable .text segments first, then mincore-resident
      runs of hot .so / binary VMAs within remaining per-UID RLIMIT_MEMLOCK headroom (3850 MiB ceiling).
    """
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
        libc.mincore.restype = ctypes.c_int
        uid_tot_kb, self_vmlck_kb = _uid_vmlck_kib()
        uid_other_kb = max(0, uid_tot_kb - self_vmlck_kb)
        eff_cap_kb = min(int(max_lock_mib) * 1024, max(0, 3850 * 1024 - uid_other_kb))
        if eff_cap_kb <= 0:
            return self_vmlck_kb
        vmas = []
        cur = None
        for ln in Path("/proc/self/smaps").read_text().splitlines():
            if re.match(r"^[0-9a-f]+-[0-9a-f]+\s+", ln):
                if cur is not None:
                    vmas.append(cur)
                parts = ln.split()
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                cur = [
                    lo,
                    hi - lo,
                    (hi - lo) // 1024,
                    parts[1],
                    parts[5] if len(parts) >= 6 else "",
                    0,
                    0,
                    0,
                ]
            elif cur is not None:
                if ln.startswith("Rss:"):
                    cur[5] = int(ln.split()[1])
                elif ln.startswith("Anonymous:"):
                    cur[6] = int(ln.split()[1])
                elif ln.startswith("Locked:"):
                    cur[7] = int(ln.split()[1])
        if cur is not None:
            vmas.append(cur)
        _SKIP_GIANT_SOS = (
            "libnccl",
            "libcusparse",
            "libcufft",
            "libcusolver",
            "libnvshmem",
            "libnvrtc",
            "libnvJitLink",
            "libcudnn_engines_",
        )
        cur_locked_kb = self_vmlck_kb
        priv_vmas = []
        file_vmas = []
        for v in vmas:
            lo, sz_b, sz_kb, perms, path, rss, anon, lck = v
            if (
                "r" not in perms
                or path.startswith("/dev/")
                or rss <= 0
                or sz_kb <= 0
                or lck >= sz_kb
            ):
                continue
            is_priv = (anon > 0) or ("w" in perms) or (not path) or path.startswith("[")
            if is_priv and sz_kb <= 1048576:
                priv_vmas.append(v)
            elif (
                include_files
                and (
                    ("x" in perms)
                    or (".so" in path)
                    or path.endswith(("python3.12", "mcts_demo"))
                )
                and not any(tag in path for tag in _SKIP_GIANT_SOS)
                and sz_kb <= 716800
                and rss >= 64
            ):
                file_vmas.append(v)
        # Pass 1: private/anon/writable VMAs via mincore runs
        for lo, sz_b, sz_kb, perms, path, rss, anon, lck in sorted(
            priv_vmas, key=lambda z: -z[5]
        ):
            rem_kb = eff_cap_kb - cur_locked_kb
            if rem_kb <= 0:
                break
            cur_locked_kb += _mlock_mincore_runs(libc, lo, sz_b, rem_kb)
        # Pass 2: executable .text segments first (smallest core libs first), then non-x .so resident runs
        if include_files:
            for lo, sz_b, sz_kb, perms, path, rss, anon, lck in sorted(
                file_vmas, key=lambda z: (-int("x" in z[3]), z[2])
            ):
                rem_kb = eff_cap_kb - cur_locked_kb
                if rem_kb <= 0:
                    break
                if "x" in perms:
                    need_kb = sz_kb - lck
                    if (
                        need_kb <= rem_kb
                        and libc.mlock(ctypes.c_void_p(lo), ctypes.c_size_t(sz_b)) == 0
                    ):
                        cur_locked_kb += need_kb
                    else:
                        cur_locked_kb += _mlock_mincore_runs(libc, lo, sz_b, rem_kb)
                else:
                    cur_locked_kb += _mlock_mincore_runs(libc, lo, sz_b, rem_kb)
        return cur_locked_kb
    except Exception:
        return 0


class SocketGpuServerV13:
    """Non-blocking Unix GPU worker supporting QZ173B01/R01 and legacy QZ170B01/R01."""

    def __init__(
        self,
        worker: Worker170,
        sock_path: str,
        weights_key: int,
        weights_sha256: str,
        *,
        protocol_mode: str = "v13",  # "v13" | "legacy170"
        trace_path: Path | None = None,
        inject_delay_ms: float = 0.0,
    ):
        self.worker = worker
        self.sock_path = sock_path
        self.weights_key = int(weights_key)
        self.weights_sha256 = str(weights_sha256)
        self.protocol_mode = protocol_mode
        self.trace_path = Path(trace_path) if trace_path else None
        self.inject_delay_ms = float(inject_delay_ms)
        self._stop = threading.Event()
        self._conn_epoch_seq = 0
        self._trace_fp = (
            self.trace_path.open("a", encoding="utf-8") if self.trace_path else None
        )
        self.batch_sizes: list[int] = []
        self.expired_skips = 0
        self.slow_peer_drops = 0

        if os.path.exists(sock_path):
            os.unlink(sock_path)
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(sock_path)
        self.server.listen(16)
        self.server.setblocking(False)
        self.mux = selectors.DefaultSelector()
        self.mux.register(self.server, selectors.EVENT_READ, None)
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self.mux.register(self._wake_r, selectors.EVENT_READ, "wake")
        self._peers: dict[socket.socket, dict[str, Any]] = {}
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _drop_peer(self, peer: socket.socket) -> None:
        self._peers.pop(peer, None)
        try:
            self.mux.unregister(peer)
        except Exception:
            pass
        try:
            peer.close()
        except OSError:
            pass

    def _queue_send(self, peer: socket.socket, data: bytes) -> None:
        st = self._peers.get(peer)
        if st is None:
            return
        if len(st["tx"]) + len(data) > MAX_TX_BUF_BYTES:
            self.slow_peer_drops += 1
            self._drop_peer(peer)
            return
        st["tx"].extend(data)
        self._flush_peer_tx(peer)

    def _flush_peer_tx(self, peer: socket.socket) -> None:
        st = self._peers.get(peer)
        if st is None:
            return
        while st["tx"]:
            try:
                n = peer.send(st["tx"])
            except BlockingIOError:
                break
            except OSError:
                self._drop_peer(peer)
                return
            if n <= 0:
                self._drop_peer(peer)
                return
            del st["tx"][:n]
        want_events = selectors.EVENT_READ | (selectors.EVENT_WRITE if st["tx"] else 0)
        if st["events"] != want_events:
            st["events"] = want_events
            try:
                self.mux.modify(peer, want_events, st)
            except Exception:
                self._drop_peer(peer)

    def _try_extract_frame(self, st: dict[str, Any]) -> tuple[str, bytes] | None:
        buf = st["buf"]
        if len(buf) < 12:
            return None
        magic = bytes(buf[:8])
        if magic == V13_REQ_MAGIC:
            total = struct.unpack_from("<I", buf, 8)[0]
            if total < V13_HDR_SIZE or total > MAX_FRAME_BYTES:
                raise ValueError(f"invalid QZ173B01 length {total}")
            if len(buf) < total:
                return None
            frame = bytes(buf[:total])
            del buf[:total]
            return ("v13", frame)
        if magic == BIN_REQ_MAGIC:
            total = struct.unpack_from("<I", buf, 8)[0]
            if total < 24 or total > MAX_FRAME_BYTES:
                raise ValueError(f"invalid QZ170B01 length {total}")
            if len(buf) < total:
                return None
            frame = bytes(buf[:total])
            del buf[:total]
            return ("v170", frame)
        raise ValueError(f"unknown frame magic {magic!r}")

    def _trace(self, rec: dict[str, Any]) -> None:
        if self._trace_fp is not None:
            self._trace_fp.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _loop(self) -> None:
        pending: list[tuple[socket.socket, str, bytes, int, int, int]] = []
        while not self._stop.is_set():
            timeout = 0.500 if not pending else 0.0
            for key, mask in self.mux.select(timeout):
                if key.data == "wake":
                    try:
                        os.read(self._wake_r, 64)
                    except OSError:
                        pass
                    continue
                peer = key.fileobj
                if peer is self.server:
                    try:
                        conn, _ = self.server.accept()
                        conn.setblocking(False)
                        self._conn_epoch_seq += 1
                        epoch = self._conn_epoch_seq
                        hello_obj = {
                            "weights_digest": self.weights_key,
                            "weights_sha256": self.weights_sha256,
                            "protocol": "QZ173"
                            if self.protocol_mode == "v13"
                            else "QZ170",
                            "conn_epoch": epoch,
                        }
                        hello = (
                            json.dumps(hello_obj, separators=(",", ":")) + "\n"
                        ).encode("utf-8")
                        st = {
                            "buf": bytearray(),
                            "tx": bytearray(),
                            "t0": None,
                            "epoch": epoch,
                            "events": selectors.EVENT_READ,
                        }
                        self._peers[conn] = st
                        self.mux.register(conn, selectors.EVENT_READ, st)
                        self._queue_send(conn, hello)
                    except OSError:
                        pass
                    continue
                st = key.data
                if mask & selectors.EVENT_WRITE:
                    self._flush_peer_tx(peer)
                    if peer not in self._peers:
                        continue
                if mask & selectors.EVENT_READ:
                    t_read = time.monotonic_ns()
                    try:
                        chunk = peer.recv(524288)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self._drop_peer(peer)
                        continue
                    if st["t0"] is None:
                        st["t0"] = t_read
                    st["buf"].extend(chunk)
                    try:
                        while True:
                            ext = self._try_extract_frame(st)
                            if ext is None:
                                break
                            kind, frame = ext
                            t_done = time.monotonic_ns()
                            pending.append(
                                (peer, kind, frame, st["t0"], t_done, st["epoch"])
                            )
                            st["t0"] = None if not st["buf"] else t_done
                    except ValueError:
                        self._drop_peer(peer)

            if not pending:
                continue

            if self.inject_delay_ms > 0.0:
                time.sleep(self.inject_delay_ms / 1000.0)

            t_dispatch = time.monotonic_ns()
            batch_reqs = []
            all_rows = []
            for peer, kind, frame, t0_ns, t_recv_ns, epoch in pending:
                if peer not in self._peers:
                    continue
                t_p0 = time.monotonic_ns()
                try:
                    if kind == "v13":
                        if self.protocol_mode != "v13":
                            self._drop_peer(peer)
                            continue
                        cmd, wdig, req_epoch, call_seq, deadline_ns, items = (
                            parse_v13_request(
                                frame,
                                self.worker.lane_id,
                                self.worker.n * self.worker.ch,
                            )
                        )
                        if req_epoch != epoch:
                            self._drop_peer(peer)
                            continue
                    else:
                        cmd, items = parse_bin_request(
                            frame, self.worker.lane_id, self.worker.n * self.worker.ch
                        )
                        wdig, req_epoch, call_seq, deadline_ns = (
                            self.weights_key,
                            epoch,
                            0,
                            0,
                        )
                except Exception:
                    self._drop_peer(peer)
                    continue
                t_p1 = time.monotonic_ns()
                if cmd == 2 or cmd == "quit":
                    self._drop_peer(peer)
                    continue
                if kind == "v13" and deadline_ns > 0:
                    min_exec_ns = 650_000 if len(items) > 1 else 350_000
                    if time.monotonic_ns() + min_exec_ns > deadline_ns:
                        self.expired_skips += 1
                        order_hash = compute_input_order_hash(items)
                        t_enc0 = time.monotonic_ns()
                        payload = encode_v13_response(
                            self.weights_key,
                            epoch,
                            call_seq,
                            order_hash,
                            items,
                            iter(()),
                            [
                                t_recv_ns - t0_ns,
                                t_p1 - t_p0,
                                0,
                                0,
                                t_dispatch - t_recv_ns,
                            ],
                            skipped_expired=True,
                        )
                        self._queue_send(peer, payload)
                        self._trace(
                            {
                                "phase": "worker_expired_skip",
                                "conn_epoch": epoch,
                                "call_seq": call_seq,
                                "t_first_recv_ns": t0_ns,
                                "t_frame_done_ns": t_recv_ns,
                                "t_dispatch_ns": t_dispatch,
                                "deadline_ns": deadline_ns,
                                "encode_ns": time.monotonic_ns() - t_enc0,
                            }
                        )
                        continue
                rows = [it for it in items if len(it["legal"]) > 0]
                batch_reqs.append(
                    (
                        peer,
                        kind,
                        items,
                        len(rows),
                        epoch,
                        call_seq,
                        deadline_ns,
                        t0_ns,
                        t_recv_ns,
                        t_p1 - t_p0,
                    )
                )
                all_rows.extend(rows)
            pending.clear()
            if not batch_reqs:
                continue

            self.batch_sizes.append(len(all_rows))
            t_gpu0 = time.monotonic_ns()
            vals, pack_ns, gpu_ns = self.worker.run_rows(all_rows, vectorized=True)
            t_gpu1 = time.monotonic_ns()
            offset = 0
            for (
                peer,
                kind,
                items,
                n_rows,
                epoch,
                call_seq,
                deadline_ns,
                t0_ns,
                t_recv_ns,
                parse_ns,
            ) in batch_reqs:
                if peer not in self._peers:
                    offset += n_rows
                    continue
                t_enc0 = time.monotonic_ns()
                sub = iter(vals[offset : offset + n_rows])
                offset += n_rows
                recv_ns = t_recv_ns - t0_ns
                queue_ns = t_dispatch - t_recv_ns
                pack_total = parse_ns + pack_ns
                if kind == "v13":
                    order_hash = compute_input_order_hash(items)
                    # Build payload first, then record actual encode duration in trace
                    payload = encode_v13_response(
                        self.weights_key,
                        epoch,
                        call_seq,
                        order_hash,
                        items,
                        sub,
                        [recv_ns, pack_total, gpu_ns, 0, queue_ns],
                        skipped_expired=False,
                    )
                    t_enc_done = time.monotonic_ns()
                    # Patch actual encode_ns (slot 3 of the 5x u64 trailer at the tail of payload)
                    payload = (
                        payload[:-16]
                        + struct.pack("<Q", t_enc_done - t_enc0)
                        + payload[-8:]
                    )
                else:
                    payload = encode_bin_response(
                        self.weights_key,
                        items,
                        sub,
                        [recv_ns, pack_total, gpu_ns, 0, queue_ns],
                    )
                    t_enc_done = time.monotonic_ns()
                self._queue_send(peer, payload)
                t_tx_queued = time.monotonic_ns()
                self._trace(
                    {
                        "phase": "worker_batch_item",
                        "conn_epoch": epoch,
                        "call_seq": call_seq,
                        "n_items": len(items),
                        "n_rows": n_rows,
                        "batch_total_rows": len(all_rows),
                        "t_first_recv_ns": t0_ns,
                        "t_frame_done_ns": t_recv_ns,
                        "t_dispatch_ns": t_dispatch,
                        "t_gpu0_ns": t_gpu0,
                        "t_gpu1_ns": t_gpu1,
                        "pack_ns": pack_ns,
                        "gpu_ns": gpu_ns,
                        "encode_ns": t_enc_done - t_enc0,
                        "tx_queue_ns": t_tx_queued - t_enc_done,
                        "deadline_ns": deadline_ns,
                        "weights_sha256": self.weights_sha256,
                    }
                )

    def close(self) -> None:
        self._stop.set()
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass
        self._thread.join(timeout=3.0)
        for peer in list(self._peers):
            self._drop_peer(peer)
        try:
            self.mux.unregister(self._wake_r)
        except Exception:
            pass
        for fd in (self._wake_r, self._wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.mux.unregister(self.server)
        except Exception:
            pass
        try:
            self.server.close()
        except OSError:
            pass
        self.mux.close()
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass
        if self._trace_fp is not None:
            self._trace_fp.flush()
            self._trace_fp.close()
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()


def load_sample_item(lane: str) -> dict[str, Any]:
    """Load one canonical probe state for CUDA graph warmup across all 9 lanes."""
    import gzip

    restore_dir = (
        Path.home() / "quantum/research/quartz_v12_convergence_20261215_run/restore168"
    )
    p = restore_dir / f"{lane}_fixed.jsonl.gz"
    if not p.is_file():
        p = (
            Path.home()
            / "quantum/research/quartz_origin168_switch_20261212_run"
            / f"{lane}_fixed.jsonl.gz"
        )
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                return json.loads(line)
    raise ValueError(f"empty sample file for lane={lane}: {p}")


ALL_LANES_V13 = (
    "tictactoe",
    "othello6",
    "othello8",
    "gravity_connect4",
    "hex5",
    "chess",
    "gomoku7",
    "gomoku15_omok",
    "go9_cn",
)


def run_multilane_server_main(
    ckpt_path: Path,
    sock_dir: Path,
    protocol_mode: str,
    ready_path: Path,
    cpu_cores: list[int] | None = None,
    mlock_mib: int | None = None,
    mlock_anon_only: bool = False,
) -> int:
    """Dedicated single-threaded subprocess serving all 9 lanes on one CUDA context (zero GIL contention)."""
    stop_flag = False

    def _on_term(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    sock_dir.mkdir(parents=True, exist_ok=True)

    net, ckpt_sha, weights_key = load_checkpoint_file(ckpt_path)
    mux = selectors.DefaultSelector()
    listeners: dict[socket.socket, tuple[str, Any]] = {}
    peers: dict[socket.socket, dict[str, Any]] = {}
    sock_paths: dict[str, str] = {}
    conn_epoch_seq = 0

    def drop_peer(peer: socket.socket) -> None:
        peers.pop(peer, None)
        try:
            mux.unregister(peer)
        except Exception:
            pass
        try:
            peer.close()
        except OSError:
            pass

    def flush_tx(peer: socket.socket) -> None:
        st = peers.get(peer)
        if st is None:
            return
        while st["tx"]:
            try:
                n = peer.send(st["tx"])
            except BlockingIOError:
                break
            except OSError:
                drop_peer(peer)
                return
            if n <= 0:
                drop_peer(peer)
                return
            del st["tx"][:n]
        want = selectors.EVENT_READ | (selectors.EVENT_WRITE if st["tx"] else 0)
        if st["events"] != want:
            st["events"] = want
            try:
                mux.modify(peer, want, st)
            except Exception:
                drop_peer(peer)

    def queue_send(peer: socket.socket, data: bytes) -> None:
        st = peers.get(peer)
        if st is None:
            return
        if len(st["tx"]) + len(data) > MAX_TX_BUF_BYTES:
            drop_peer(peer)
            return
        st["tx"].extend(data)
        flush_tx(peer)

    def try_extract(st: dict[str, Any]) -> tuple[str, bytes] | None:
        buf = st["buf"]
        if len(buf) < 12:
            return None
        magic = bytes(buf[:8])
        if magic == V13_REQ_MAGIC:
            total = struct.unpack_from("<I", buf, 8)[0]
            if total < V13_HDR_SIZE or total > MAX_FRAME_BYTES:
                raise ValueError(f"invalid QZ173B01 length {total}")
            if len(buf) < total:
                return None
            frame = bytes(buf[:total])
            del buf[:total]
            return ("v13", frame)
        if magic == BIN_REQ_MAGIC:
            total = struct.unpack_from("<I", buf, 8)[0]
            if total < 24 or total > MAX_FRAME_BYTES:
                raise ValueError(f"invalid QZ170B01 length {total}")
            if len(buf) < total:
                return None
            frame = bytes(buf[:total])
            del buf[:total]
            return ("v170", frame)
        raise ValueError(f"unknown frame magic {magic!r}")

    try:
        for lane in ALL_LANES_V13:
            worker = make_worker173(
                net, lane, load_sample_item(lane), batch_tiers=DEFAULT_BATCH_TIERS_173
            )
            sp_path = sock_dir / f"{lane}.sock"
            if sp_path.exists():
                sp_path.unlink()
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            ls.bind(str(sp_path))
            ls.listen(16)
            ls.setblocking(False)
            mux.register(ls, selectors.EVENT_READ, ("listen", lane, worker))
            listeners[ls] = (lane, worker)
            sock_paths[lane] = str(sp_path)

        if cpu_cores:
            try:
                os.sched_setaffinity(0, set(int(c) for c in cpu_cores))
            except OSError:
                pass
        eff_include_files = (protocol_mode == "v13") and (not mlock_anon_only)
        eff_mlock_mib = (
            int(mlock_mib)
            if mlock_mib is not None
            else (2050 if eff_include_files else 450)
        )
        locked_kib = mlock_resident_pages(
            eff_mlock_mib, include_files=eff_include_files
        )
        tmp_ready = ready_path.with_suffix(".tmp")
        tmp_ready.write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "ckpt_sha256": ckpt_sha,
                    "weights_key": int(weights_key),
                    "protocol_mode": protocol_mode,
                    "mlocked_kib": locked_kib,
                    "mlock_include_files": eff_include_files,
                    "socks": sock_paths,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_ready, ready_path)

        gc.collect()
        gc.freeze()
        gc.disable()
        pending: list[tuple[socket.socket, Any, str, bytes, int, int, int]] = []
        dispatched_batches = 0
        post_warmup_relocked = False
        while not stop_flag:
            events = mux.select(0.250 if not pending else 0.0)
            if not events and not pending:
                gc.collect(0)
                continue
            for key, mask in events:
                data = key.data
                if isinstance(data, tuple) and data[0] == "listen":
                    _, lane, worker = data
                    try:
                        conn, _ = key.fileobj.accept()
                        conn.setblocking(False)
                        conn_epoch_seq += 1
                        ep = conn_epoch_seq
                        hello = (
                            json.dumps(
                                {
                                    "weights_digest": int(weights_key),
                                    "weights_sha256": ckpt_sha,
                                    "protocol": "QZ173"
                                    if protocol_mode == "v13"
                                    else "QZ170",
                                    "conn_epoch": ep,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode("utf-8")
                        st = {
                            "buf": bytearray(),
                            "tx": bytearray(),
                            "t0": None,
                            "epoch": ep,
                            "events": selectors.EVENT_READ,
                            "worker": worker,
                            "lane": lane,
                        }
                        peers[conn] = st
                        mux.register(conn, selectors.EVENT_READ, st)
                        queue_send(conn, hello)
                    except OSError:
                        pass
                    continue
                peer = key.fileobj
                st = data
                if mask & selectors.EVENT_WRITE:
                    flush_tx(peer)
                    if peer not in peers:
                        continue
                if mask & selectors.EVENT_READ:
                    t_read = time.monotonic_ns()
                    try:
                        chunk = peer.recv(524288)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        drop_peer(peer)
                        continue
                    if st["t0"] is None:
                        st["t0"] = t_read
                    st["buf"].extend(chunk)
                    try:
                        while True:
                            ext = try_extract(st)
                            if ext is None:
                                break
                            kind, frame = ext
                            t_done = time.monotonic_ns()
                            pending.append(
                                (
                                    peer,
                                    st["worker"],
                                    kind,
                                    frame,
                                    st["t0"],
                                    t_done,
                                    st["epoch"],
                                )
                            )
                            st["t0"] = None if not st["buf"] else t_done
                    except ValueError:
                        drop_peer(peer)

            if not pending:
                continue
            by_worker: dict[int, list] = {}
            for item in pending:
                by_worker.setdefault(id(item[1]), []).append(item)
            pending.clear()
            for grp in by_worker.values():
                worker = grp[0][1]
                t_dispatch = time.monotonic_ns()
                batch_reqs = []
                all_rows = []
                for peer, _w, kind, frame, t0_ns, t_recv_ns, ep in grp:
                    if peer not in peers:
                        continue
                    t_p0 = time.monotonic_ns()
                    try:
                        if kind == "v13":
                            if protocol_mode != "v13":
                                drop_peer(peer)
                                continue
                            cmd, _wdig, req_ep, call_seq, deadline_ns, items = (
                                parse_v13_request(
                                    frame, worker.lane_id, worker.n * worker.ch
                                )
                            )
                            if req_ep != ep:
                                drop_peer(peer)
                                continue
                        else:
                            cmd, items = parse_bin_request(
                                frame, worker.lane_id, worker.n * worker.ch
                            )
                            call_seq, deadline_ns = 0, 0
                    except Exception:
                        drop_peer(peer)
                        continue
                    t_p1 = time.monotonic_ns()
                    if cmd == 2 or cmd == "quit":
                        drop_peer(peer)
                        continue
                    if kind == "v13" and deadline_ns > 0:
                        min_exec_ns = 650_000 if len(items) > 1 else 350_000
                        if time.monotonic_ns() + min_exec_ns > deadline_ns:
                            order_hash = compute_input_order_hash(items)
                            payload = encode_v13_response(
                                int(weights_key),
                                ep,
                                call_seq,
                                order_hash,
                                items,
                                iter(()),
                                [
                                    t_recv_ns - t0_ns,
                                    t_p1 - t_p0,
                                    0,
                                    0,
                                    t_dispatch - t_recv_ns,
                                ],
                                skipped_expired=True,
                            )
                            queue_send(peer, payload)
                            continue
                    rows = [it for it in items if len(it["legal"]) > 0]
                    batch_reqs.append(
                        (
                            peer,
                            kind,
                            items,
                            len(rows),
                            ep,
                            call_seq,
                            t0_ns,
                            t_recv_ns,
                            t_p1 - t_p0,
                        )
                    )
                    all_rows.extend(rows)
                if not batch_reqs:
                    continue
                vals, pack_ns, gpu_ns = worker.run_rows(all_rows, vectorized=True)
                offset = 0
                for (
                    peer,
                    kind,
                    items,
                    n_rows,
                    ep,
                    call_seq,
                    t0_ns,
                    t_recv_ns,
                    parse_ns,
                ) in batch_reqs:
                    if peer not in peers:
                        offset += n_rows
                        continue
                    t_enc0 = time.monotonic_ns()
                    sub = iter(vals[offset : offset + n_rows])
                    offset += n_rows
                    recv_ns = t_recv_ns - t0_ns
                    queue_ns = t_dispatch - t_recv_ns
                    pack_total = parse_ns + pack_ns
                    if kind == "v13":
                        order_hash = compute_input_order_hash(items)
                        payload = encode_v13_response(
                            int(weights_key),
                            ep,
                            call_seq,
                            order_hash,
                            items,
                            sub,
                            [recv_ns, pack_total, gpu_ns, 0, queue_ns],
                            skipped_expired=False,
                        )
                        t_enc_done = time.monotonic_ns()
                        payload = (
                            payload[:-16]
                            + struct.pack("<Q", t_enc_done - t_enc0)
                            + payload[-8:]
                        )
                    else:
                        payload = encode_bin_response(
                            int(weights_key),
                            items,
                            sub,
                            [recv_ns, pack_total, gpu_ns, 0, queue_ns],
                        )
                    queue_send(peer, payload)
                dispatched_batches += 1
                if not post_warmup_relocked and dispatched_batches >= 36:
                    post_warmup_relocked = True
                    mlock_resident_pages(eff_mlock_mib, include_files=False)
    finally:
        gc.unfreeze()
        gc.enable()
        for peer in list(peers):
            drop_peer(peer)
        for ls in list(listeners):
            try:
                mux.unregister(ls)
            except Exception:
                pass
            try:
                ls.close()
            except OSError:
                pass
        mux.close()
        for sp_path in sock_paths.values():
            try:
                if os.path.exists(sp_path):
                    os.unlink(sp_path)
            except OSError:
                pass
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
    return 0


class SubprocessMultiLaneWorkerV13:
    """Spawns a dedicated single-threaded Python CUDA worker process serving all 9 lanes."""

    def __init__(
        self,
        ckpt_path: Path,
        protocol_mode: str = "v13",
        startup_timeout_s: float = 180.0,
        cpu_cores: list[int] | None = None,
        mlock_mib: int | None = None,
        mlock_anon_only: bool = False,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.protocol_mode = protocol_mode
        self._td = tempfile.TemporaryDirectory(prefix=f"q13_mw_{protocol_mode}_")
        td = Path(self._td.name)
        self._sock_dir = td / "socks"
        self._ready_path = td / "ready.json"
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
        )
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "--serve-multilane",
            "--ckpt",
            str(self.ckpt_path),
            "--sock-dir",
            str(self._sock_dir),
            "--protocol",
            protocol_mode,
            "--ready",
            str(self._ready_path),
        ]
        if cpu_cores:
            cmd.extend(["--cpu-cores", ",".join(str(int(c)) for c in cpu_cores)])
        if mlock_mib is not None:
            cmd.extend(["--mlock-mib", str(int(mlock_mib))])
        if mlock_anon_only:
            cmd.append("--mlock-anon-only")
        self.proc = sp.Popen(cmd, cwd=str(SRC), env=env)
        t_end = time.monotonic() + startup_timeout_s
        while time.monotonic() < t_end:
            if self.proc.poll() is not None:
                self._td.cleanup()
                raise RuntimeError(
                    f"SubprocessMultiLaneWorkerV13 exited early rc={self.proc.returncode}"
                )
            if self._ready_path.is_file():
                break
            time.sleep(0.05)
        if not self._ready_path.is_file():
            self.close()
            raise TimeoutError(
                f"SubprocessMultiLaneWorkerV13 failed to become ready in {startup_timeout_s}s"
            )
        info = json.loads(self._ready_path.read_text(encoding="utf-8"))
        self.ckpt_sha = str(info["ckpt_sha256"])
        self.weights_key = int(info["weights_key"])
        self._socks = dict(info["socks"])

    def sock_for(self, lane: str) -> str:
        return self._socks[lane]

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except sp.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            self._td.cleanup()


__all__ = [
    "ALL_LANES_V13",
    "DEFAULT_BATCH_TIERS_173",
    "SocketGpuServerV13",
    "SubprocessMultiLaneWorkerV13",
    "V13_REQ_MAGIC",
    "V13_RESP_MAGIC",
    "compute_input_order_hash",
    "load_checkpoint_file",
    "load_sample_item",
    "make_worker173",
    "mlock_resident_pages",
    "munlockall_best_effort",
    "sha256_file",
]


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--serve-multilane", action="store_true")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sock-dir", type=Path, required=True)
    ap.add_argument("--protocol", default="v13")
    ap.add_argument("--ready", type=Path, required=True)
    ap.add_argument("--cpu-cores", type=str, default="")
    ap.add_argument("--mlock-mib", type=int, default=None)
    ap.add_argument("--mlock-anon-only", action="store_true")
    args = ap.parse_args()
    cores = [int(x) for x in args.cpu_cores.split(",") if x.strip()] or None
    rc = run_multilane_server_main(
        args.ckpt,
        args.sock_dir,
        args.protocol,
        args.ready,
        cpu_cores=cores,
        mlock_mib=args.mlock_mib,
        mlock_anon_only=bool(args.mlock_anon_only),
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
