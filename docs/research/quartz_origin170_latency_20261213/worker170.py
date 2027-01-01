"""Origin170 persistent CUDA GPU worker supporting JSON bridge/unix, QZ170B01 binary input,
QZ170R01 packed binary output, vectorized Chess LUT / zero-copy packing, and bounded-window
concurrent multi-root CUDA graph coalescing."""

import json
import selectors
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

from common170 import CKPT_SMALL, CKPT_WIDE, LANE_ID, digest
from model168 import Q, batch, decode_chess_action, make
from training169 import Reader, relative

BIN_REQ_MAGIC = b"QZ170B01"
BIN_RESP_MAGIC = b"QZ170R01"


def build_chess_lut():
    """Precompute exact (src, dst, kind) table for all valid (player, action) chess tuples."""
    lut = np.full((2, 4672, 3), -99, dtype=np.int64)
    for p_idx, player in enumerate((1, -1)):
        for a in range(4672):
            try:
                src, dst, kind, _ = decode_chess_action(a, player)
                lut[p_idx, a, 0] = src
                lut[p_idx, a, 1] = dst
                lut[p_idx, a, 2] = kind
            except ValueError:
                pass
    return lut


CHESS_LUT = build_chess_lut()


class DeployWide170(Reader):
    def forward(self, b):
        r = self.core(b)
        c = r["capsules"]
        r["value"] = self.core.val_head(
            torch.cat([c.mean(1) + self.delta(relative(c)), b["G"]], 1)
        ).squeeze(-1)
        return r


def load_checkpoint(kind: str):
    """Load frozen pretrained 'small' (128K) or 'wide' (1.32M) checkpoint onto CUDA."""
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if kind == "small":
        path = CKPT_SMALL
        net = make(True)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cuda"))
    elif kind == "wide":
        path = CKPT_WIDE
        x = torch.load(path, weights_only=True, map_location="cuda")
        assert x["cfg"]["moment"] and x["cfg"]["source"] == "fixed"
        net = DeployWide170(True).cuda()
        net.load_state_dict(x["model_state_dict"])
    else:
        raise ValueError(f"unknown ckpt kind: {kind}")
    net.eval()
    sha = digest(path)
    key = int(sha[:16], 16)
    return net, sha, key


def _predict(net, t):
    out = net(t)
    return torch.cat((out["value"][:, None], out["logits"].softmax(1)), dim=1)


class GraphTier:
    def __init__(self, net, sample, lane, n, ch, L, B):
        self.B = B
        self.n = n
        self.ch = ch
        self.L = L
        self.lane = lane
        self.meta = Q.LANE_META[lane]
        self.dev = {"E": sample["E"]}
        self.cpu = {}
        self.view = {}
        action_keys = {"A_src", "A_dst", "A_type", "M"}
        for k in ("X", "G", "tok_mask", "A_src", "A_dst", "A_type", "M"):
            size = (B, L) if k in action_keys else (B, *sample[k].shape[1:])
            h = torch.zeros(size, dtype=sample[k].dtype, pin_memory=True)
            if k not in action_keys:
                h.copy_(sample[k].cpu().expand(size))
            self.cpu[k] = h
            self.view[k] = h.numpy()
            self.dev[k] = torch.empty_like(h, device="cuda")

        # Warmup and capture static CUDA graph for batch size B
        self.view["M"].fill(False)
        self.view["M"][:, 0] = True
        for k, host in self.cpu.items():
            self.dev[k].copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            for _ in range(5):
                _predict(net, self.dev)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = _predict(net, self.dev)
        self.out_host = torch.empty((B, 1 + L), dtype=torch.float32, pin_memory=True)

    def pack_and_copy(self, rows, vectorized: bool):
        a = self.view
        lane, n, ch = self.lane, self.n, self.ch
        max_ply = self.meta["max_ply"]
        a["M"].fill(False)
        a["M"][:, 0] = True
        for i, row in enumerate(rows):
            legal = row["legal"]
            l = len(legal)
            assert l > 0 and l <= self.L
            x = a["X"][i]
            pl = row["planes"]
            if isinstance(pl, np.ndarray):
                x[:, :ch] = pl.reshape(ch, n).T
            else:
                x[:, :ch] = np.asarray(pl, np.float32).reshape(ch, n).T
            g = a["G"][i]
            g[0] = row["player"]
            g[1] = row["ply"] / max_ply
            g[5] = l / max(1, row["n_actions"])
            a["M"][i, :l] = True
            src = a["A_src"][i, :l]
            dst = a["A_dst"][i, :l]
            kind = a["A_type"][i, :l]
            src.fill(-1)
            if lane == "chess":
                if vectorized:
                    leg_arr = (
                        legal
                        if isinstance(legal, np.ndarray)
                        else np.asarray(legal, dtype=np.int64)
                    )
                    p_idx = 0 if row["player"] == 1 else 1
                    decoded = CHESS_LUT[p_idx, leg_arr]
                    assert (decoded[:, 0] >= 0).all(), (
                        "invalid chess action in binary frame"
                    )
                    src[:] = decoded[:, 0]
                    dst[:] = decoded[:, 1]
                    kind[:] = decoded[:, 2]
                else:
                    for j, mv in enumerate(legal):
                        src[j], dst[j], kind[j] = decode_chess_action(
                            int(mv), row["player"]
                        )[:3]
            elif lane == "gravity_connect4":
                r, c = self.dev["E"]
                empty = (np.abs(x[:, 0]) + np.abs(x[:, 1]) <= 0.5).reshape(r, c)
                if vectorized:
                    leg_arr = (
                        legal
                        if isinstance(legal, np.ndarray)
                        else np.asarray(legal, dtype=np.int64)
                    )
                    cols = leg_arr % c
                    dst[:] = empty[:, cols].argmax(axis=0) * c + cols
                    kind.fill(1)
                else:
                    for j, mv in enumerate(legal):
                        col = int(mv) % c
                        dst[j] = int(empty[:, col].argmax()) * c + col
                    kind.fill(1)
            else:
                dst[:] = legal
                passed = dst >= n
                kind[:] = passed * 7
                dst[passed] = -1
        for k, host in self.cpu.items():
            self.dev[k].copy_(host, non_blocking=True)

    def run_slice(self, rows, vectorized: bool):
        t0 = time.perf_counter_ns()
        self.pack_and_copy(rows, vectorized)
        t1 = time.perf_counter_ns()
        self.graph.replay()
        m = len(rows)
        self.out_host[:m].copy_(self.output[:m], non_blocking=False)
        t2 = time.perf_counter_ns()
        return self.out_host[:m].numpy().copy(), (t1 - t0), (t2 - t1)


class Worker170:
    def __init__(self, net, lane, probe, batch_tiers=(12, 48)):
        t_init = time.perf_counter()
        self.net = net
        self.lane = lane
        self.lane_id = LANE_ID[lane]
        self.meta = Q.LANE_META[lane]
        sample = batch([probe])
        self.n = sample["X"].size(1)
        self.ch = len(probe["planes"]) // self.n
        self.L = 256 if lane == "chess" else self.n + 1
        self.tiers = [
            GraphTier(net, sample, lane, self.n, self.ch, self.L, b)
            for b in sorted(batch_tiers)
        ]
        self.fallback = 0
        self.warmup_ms = (time.perf_counter() - t_init) * 1e3

    @torch.inference_mode()
    def run_rows(self, rows, vectorized: bool = True):
        if not rows:
            return np.empty((0, 1 + self.L), dtype=np.float32), 0, 0
        m = len(rows)
        max_b = self.tiers[-1].B
        if m <= max_b:
            for tier in self.tiers:
                if m <= tier.B:
                    return tier.run_slice(rows, vectorized)
        # Chunk across largest static CUDA graph tier cleanly
        outs = []
        pack_ns = 0
        gpu_ns = 0
        tier = self.tiers[-1]
        for off in range(0, m, max_b):
            chunk = rows[off : off + max_b]
            o, pns, gns = tier.run_slice(chunk, vectorized)
            outs.append(o)
            pack_ns += pns
            gpu_ns += gns
        return np.concatenate(outs, axis=0), pack_ns, gpu_ns


def parse_bin_request(frame: bytes, expected_lane_id: int, expected_planes_len: int):
    """Strictly validate and zero-copy parse QZ170B01 frame."""
    if len(frame) < 24:
        raise ValueError("frame shorter than 24B header")
    magic, total_bytes, cmd, lane_id, n_items, wdig = struct.unpack_from(
        "<8sIBBHQ", frame, 0
    )
    if magic != BIN_REQ_MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if total_bytes != len(frame):
        raise ValueError(f"length mismatch {total_bytes} != {len(frame)}")
    if cmd == 2:
        return "quit", []
    if cmd != 1:
        raise ValueError(f"unknown cmd {cmd}")
    if lane_id != expected_lane_id:
        raise ValueError(f"lane mismatch {lane_id} != {expected_lane_id}")
    off = 24
    items = []
    for _ in range(n_items):
        if off + 16 > total_bytes:
            raise ValueError("truncated item header")
        player, _pad, ply, n_actions, n_planes, n_legal = struct.unpack_from(
            "<bbHIII", frame, off
        )
        off += 16
        if n_planes != expected_planes_len:
            raise ValueError(f"planes len {n_planes} != {expected_planes_len}")
        leg_end = off + 4 * n_legal
        pl_end = leg_end + 4 * n_planes
        if pl_end > total_bytes:
            raise ValueError("truncated item body")
        legal = np.frombuffer(frame, dtype="<u4", count=n_legal, offset=off).astype(
            np.int64, copy=False
        )
        planes = np.frombuffer(frame, dtype="<f4", count=n_planes, offset=leg_end)
        if not np.isfinite(planes).all():
            raise ValueError("non-finite plane float in binary request")
        if n_legal > 0 and (legal.min() < 0 or legal.max() >= n_actions):
            raise ValueError("out-of-bounds legal action in binary request")
        items.append(
            dict(
                player=int(player),
                ply=int(ply),
                n_actions=int(n_actions),
                legal=legal,
                planes=planes,
            )
        )
        off = pl_end
    if off != total_bytes:
        raise ValueError(f"trailing bytes {total_bytes - off}")
    return "eval_batch", items


def encode_bin_response(weights_digest: int, items, vals_iter, timings_ns) -> bytes:
    parts = []
    body_len = 0
    for item in items:
        l = len(item["legal"])
        if l == 0:
            parts.append(struct.pack("<If", 0, 0.0))
            body_len += 8
        else:
            vec = next(vals_iter)
            val = float(vec[0])
            probs = np.ascontiguousarray(vec[1 : 1 + l], dtype="<f4")
            parts.append(struct.pack("<If", l, val))
            parts.append(probs.tobytes())
            body_len += 8 + 4 * l
    trailer = struct.pack("<5I", *(min(int(t), 0xFFFF_FFFF) for t in timings_ns))
    body_len += 20
    total = 24 + body_len
    hdr = struct.pack("<8sIHHQ", BIN_RESP_MAGIC, total, 1, len(items), weights_digest)
    return hdr + b"".join(parts) + trailer


def encode_json_response(weights_digest: int, items, vals_iter, timings_ns) -> bytes:
    results = []
    for item in items:
        legal = item["legal"]
        if len(legal) == 0:
            results.append(dict(value=0.0, policy=[]))
        else:
            vec = next(vals_iter)
            leg_list = legal.tolist() if isinstance(legal, np.ndarray) else legal
            results.append(
                dict(
                    value=float(vec[0]),
                    policy=list(zip(leg_list, vec[1 : 1 + len(leg_list)].tolist())),
                )
            )
    obj = dict(
        weights_digest=weights_digest,
        results=results,
        worker_timings_ns=[int(t) for t in timings_ns],
    )
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


class SocketGpuServer170:
    """Background persistent Unix-socket GPU inference server supporting all F0-F5 protocols."""

    def __init__(
        self,
        worker: Worker170,
        sock_path: str,
        weights_key: int,
        bin_in: bool = True,
        bin_out: bool = True,
        vectorized: bool = True,
        coalesce_ms: float = 0.0,
    ):
        self.worker = worker
        self.sock_path = sock_path
        self.weights_key = weights_key
        self.bin_in = bin_in
        self.bin_out = bin_out
        self.vectorized = vectorized
        self.coalesce_s = max(0.0, coalesce_ms / 1000.0)
        self._stop = threading.Event()
        self.service_lat_ms = []
        self.batch_sizes = []
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(sock_path)
        self.server.listen(32)
        self.server.setblocking(False)
        self.mux = selectors.DefaultSelector()
        self.mux.register(self.server, selectors.EVENT_READ)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _try_extract_frame(self, state):
        buf = state["buf"]
        if self.bin_in:
            if len(buf) < 12:
                return None
            total = struct.unpack_from("<I", buf, 8)[0]
            if len(buf) < total:
                return None
            frame = bytes(buf[:total])
            del buf[:total]
            return frame
        nl = buf.find(b"\n")
        if nl < 0:
            return None
        frame = bytes(buf[: nl + 1])
        del buf[: nl + 1]
        return frame

    def _loop(self):
        hello = (
            json.dumps(dict(weights_digest=self.weights_key), separators=(",", ":"))
            + "\n"
        ).encode()
        pending = []  # list of (peer, frame, t_first_byte_ns, t_recv_done_ns)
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
                    self.mux.unregister(peer)
                    peer.close()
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

            # Optional bounded micro-batch coalescing window across concurrent roots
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
                            self.mux.unregister(peer)
                            peer.close()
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

            # Parse and execute coalesced batch
            batch_reqs = []
            all_rows = []
            t_dispatch = time.perf_counter_ns()
            for peer, frame, t0_ns, t_recv_ns in pending:
                t_p0 = time.perf_counter_ns()
                if self.bin_in:
                    cmd, items = parse_bin_request(
                        frame, self.worker.lane_id, self.worker.n * self.worker.ch
                    )
                else:
                    req = json.loads(frame)
                    cmd = req.get("cmd")
                    items = req.get("items", [])
                t_p1 = time.perf_counter_ns()
                if cmd == "quit":
                    try:
                        self.mux.unregister(peer)
                    except Exception:
                        pass
                    peer.close()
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
                # Encode response with worker timings
                if self.bin_out:
                    # Estimate enc_ns after encode or put pre-send ns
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
                    pass
                t_end = time.perf_counter_ns()
                self.service_lat_ms.append(
                    (t_end - t_dispatch + queue_ns + recv_ns) / 1e6
                )

    def close(self):
        self._stop.set()
        self.thread.join(timeout=5.0)
        for key in list(self.mux.get_map().values()):
            try:
                self.mux.unregister(key.fileobj)
                key.fileobj.close()
            except Exception:
                pass
        self.mux.close()
        try:
            Path(self.sock_path).unlink(missing_ok=True)
        except Exception:
            pass
