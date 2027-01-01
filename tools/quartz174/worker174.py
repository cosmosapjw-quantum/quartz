"""Origin174 persistent GPU socket server wrapper with cryptographic weights_sha256 hello handshake.

Subclasses Origin170's SocketGpuServer170 without modifying any historical Origin165-173 files.
"""

from __future__ import annotations

import hashlib
import json
import selectors
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC173 = ROOT / "docs/research/quartz_origin173_prod_release_20261214"
if str(DOC173) not in sys.path:
    sys.path.insert(0, str(DOC173))

from common173 import (  # noqa: E402
    ALL_LANES,
    CKPT_COMBO171,
    CKPT_SMALL,
    CKPT_WIDE,
    FAMILY,
    LANE_ID,
    OLD166,
    RUN171,
    digest,
)
from worker170 import (  # noqa: E402
    SocketGpuServer170,
    Worker170,
    encode_bin_response,
    encode_json_response,
    parse_bin_request,
)
from worker173 import (  # noqa: E402
    DEFAULT_BATCH_TIERS_173,
    load_checkpoint_file,
    make_worker173,
)


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SocketGpuServer174(SocketGpuServer170):
    """SocketGpuServer170 subclass whose hello handshake includes cryptographic `weights_sha256`."""

    def __init__(
        self,
        worker: Worker170,
        sock_path: str,
        weights_key: int,
        weights_sha256: str,
        bin_in: bool = True,
        bin_out: bool = True,
        vectorized: bool = True,
        coalesce_ms: float = 0.0,
    ):
        self.weights_sha256 = str(weights_sha256)
        super().__init__(
            worker=worker,
            sock_path=sock_path,
            weights_key=weights_key,
            bin_in=bin_in,
            bin_out=bin_out,
            vectorized=vectorized,
            coalesce_ms=coalesce_ms,
        )

    def _loop(self):
        hello = (
            json.dumps(
                {
                    "weights_digest": self.weights_key,
                    "weights_sha256": self.weights_sha256,
                },
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        pending = []

        def _drop_peer(mux, p):
            try:
                mux.unregister(p)
            except (KeyError, ValueError, OSError):
                pass
            try:
                p.close()
            except OSError:
                pass

        while not self._stop.is_set():
            timeout = 0.002 if not pending else 0.0
            for key, _ in self.mux.select(timeout):
                peer = key.fileobj
                if peer is self.server:
                    try:
                        conn, _ = self.server.accept()
                        conn.setblocking(False)
                        conn.sendall(hello)
                        self.mux.register(
                            conn, selectors.EVENT_READ, dict(buf=bytearray(), t0=None)
                        )
                    except OSError:
                        pass
                    continue
                st = key.data
                try:
                    chunk = peer.recv(524288)
                except BlockingIOError:
                    continue
                except OSError:
                    chunk = b""
                if not chunk:
                    _drop_peer(self.mux, peer)
                    continue
                now_ns = time.perf_counter_ns()
                if st["t0"] is None:
                    st["t0"] = now_ns
                st["buf"].extend(chunk)
                while True:
                    frame = self._try_extract_frame(st)
                    if frame is None:
                        break
                    t_done = time.perf_counter_ns()
                    pending.append((peer, frame, st["t0"], t_done))
                    st["t0"] = None if not st["buf"] else t_done

            if not pending:
                continue

            if self.coalesce_s > 0.0 and len(pending) < 4:
                deadline = time.perf_counter() + self.coalesce_s
                while time.perf_counter() < deadline and len(pending) < 4:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    evts = self.mux.select(min(rem, 0.00005))
                    if not evts:
                        continue
                    for key, _ in evts:
                        peer = key.fileobj
                        if peer is self.server:
                            try:
                                conn, _ = self.server.accept()
                                conn.setblocking(False)
                                conn.sendall(hello)
                                self.mux.register(
                                    conn,
                                    selectors.EVENT_READ,
                                    dict(buf=bytearray(), t0=None),
                                )
                            except OSError:
                                pass
                            continue
                        st = key.data
                        try:
                            chunk = peer.recv(524288)
                        except (BlockingIOError, OSError):
                            continue
                        if not chunk:
                            _drop_peer(self.mux, peer)
                            continue
                        now_ns = time.perf_counter_ns()
                        if st["t0"] is None:
                            st["t0"] = now_ns
                        st["buf"].extend(chunk)
                        while True:
                            frame = self._try_extract_frame(st)
                            if frame is None:
                                break
                            t_done = time.perf_counter_ns()
                            pending.append((peer, frame, st["t0"], t_done))
                            st["t0"] = None if not st["buf"] else t_done

            batch_reqs = []
            all_rows = []
            t_dispatch = time.perf_counter_ns()
            for peer, frame, t0_ns, t_recv_ns in pending:
                t_p0 = time.perf_counter_ns()
                try:
                    if self.bin_in:
                        cmd, items = parse_bin_request(
                            frame, self.worker.lane_id, self.worker.n * self.worker.ch
                        )
                    else:
                        req = json.loads(frame)
                        cmd = req.get("cmd")
                        items = req.get("items", [])
                except Exception:
                    _drop_peer(self.mux, peer)
                    continue
                t_p1 = time.perf_counter_ns()
                if cmd == "quit":
                    _drop_peer(self.mux, peer)
                    continue
                rows = [it for it in items if len(it["legal"]) > 0]
                batch_reqs.append(
                    (
                        peer,
                        items,
                        len(rows),
                        t_recv_ns - t0_ns,
                        t_dispatch - t_recv_ns,
                        t_p1 - t_p0,
                    )
                )
                all_rows.extend(rows)
            pending.clear()
            if not batch_reqs:
                continue

            self.batch_sizes.append(len(all_rows))
            vals, pack_ns, gpu_ns = self.worker.run_rows(
                all_rows, vectorized=self.vectorized
            )
            offset = 0
            for peer, items, n_rows, recv_ns, queue_ns, parse_ns in batch_reqs:
                t_enc0 = time.perf_counter_ns()
                sub = iter(vals[offset : offset + n_rows])
                offset += n_rows
                t_pack_total = parse_ns + pack_ns
                if self.bin_out:
                    t_enc_mid = time.perf_counter_ns() - t_enc0
                    payload = encode_bin_response(
                        self.weights_key,
                        items,
                        sub,
                        [recv_ns, t_pack_total, gpu_ns, t_enc_mid, queue_ns],
                    )
                else:
                    t_enc_mid = time.perf_counter_ns() - t_enc0
                    payload = encode_json_response(
                        self.weights_key,
                        items,
                        sub,
                        [recv_ns, t_pack_total, gpu_ns, t_enc_mid, queue_ns],
                    )
                try:
                    peer.setblocking(True)
                    peer.sendall(payload)
                    peer.setblocking(False)
                except OSError:
                    _drop_peer(self.mux, peer)
                t_end = time.perf_counter_ns()
                self.service_lat_ms.append(
                    (t_end - t_dispatch + queue_ns + recv_ns) / 1e6
                )


__all__ = [
    "ALL_LANES",
    "CKPT_COMBO171",
    "CKPT_SMALL",
    "CKPT_WIDE",
    "DEFAULT_BATCH_TIERS_173",
    "FAMILY",
    "LANE_ID",
    "OLD166",
    "RUN171",
    "SocketGpuServer174",
    "Worker170",
    "digest",
    "load_checkpoint_file",
    "make_worker173",
    "sha256_file",
]
