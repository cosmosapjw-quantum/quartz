"""One persistent CUDA worker for both arena players, using private Unix sockets."""

import sys
import socket
from pathlib import Path


def bridge(path):
    # Keep startup independent of PyTorch. The server supplies the hello message.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(path)
        with s.makefile("rb") as f:

            def reply():
                r = f.readline()
                if not r:
                    raise EOFError("GPU worker exited")
                sys.stdout.buffer.write(r)
                sys.stdout.buffer.flush()

            reply()
            for request in sys.stdin.buffer:
                if request.strip() == b'{"cmd":"quit"}':
                    break
                s.sendall(request)
                reply()


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "bridge":
    bridge(sys.argv[2])
    sys.exit(0)

import gzip, json, math, selectors, subprocess, tempfile, time
import numpy as np
from common169 import D, RUN, PREV, OLD, BIN, FAMILY, digest
import os

if "Q169_BIN" in os.environ:
    BIN = Path(os.environ["Q169_BIN"])
from model168 import make, batch, torch, Q, decode_chess_action

CKPT = PREV / "model_168_1_event.pt"
B = 12
MODES = ("classic", "fast")


def held(lane):
    def key(a):
        return (a["player"], tuple(a["planes"]), tuple(sorted(a["legal"])))

    seen = set()
    out = []
    for src in ("fixed", "event", "test"):
        with gzip.open(PREV / f"{lane}_{src}.jsonl.gz") as f:
            for line in f:
                item = json.loads(line)
                k = key(item)
                if src == "test" and k not in seen and item["legal"]:
                    item.pop("visit_probs", None)
                    out.append(item)
                seen.add(k)
    assert len(out) >= B, (lane, len(out))
    return out[: 2 * B]


def predict(net, t):
    out = net(t)
    return torch.cat((out["value"][:, None], out["logits"].softmax(1)), dim=1)


class Worker:
    """Per-lane static layout, no response memoization."""

    def __init__(self, net, lane, probe):
        self.net, self.lane = net, lane
        self.meta = Q.LANE_META[lane]
        self.fallback = 0
        sample = batch([probe])
        self.n = n = sample["X"].size(1)
        self.ch = len(probe["planes"]) // n
        self.L = L = 256 if lane == "chess" else n + 1
        self.dev = {"E": sample["E"]}
        self.cpu, self.view = {}, {}
        action = {"A_src", "A_dst", "A_type", "M"}
        for k in ("X", "G", "tok_mask", "A_src", "A_dst", "A_type", "M"):
            size = (B, L) if k in action else (B, *sample[k].shape[1:])
            h = torch.zeros(size, dtype=sample[k].dtype, pin_memory=True)
            if k not in action:
                h.copy_(sample[k].cpu().expand(size))
            self.cpu[k] = h
            self.view[k] = h.numpy()
            self.dev[k] = torch.empty_like(h, device="cuda")
        self.pack([probe])
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            for _ in range(5):
                predict(self.net, self.dev)
        side.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.output = predict(self.net, self.dev)

    def pack(self, rows):
        a = self.view
        lane, n, ch = self.lane, self.n, self.ch
        a["M"].fill(False)
        a["M"][:, 0] = True  # nonempty mask even on ignored padding rows
        for i, row in enumerate(rows):
            legal = row["legal"]
            l = len(legal)
            assert row["lane"] == lane and l > 0 and len(row["planes"]) == n * ch
            x = a["X"][i]
            x[:, :ch] = np.asarray(row["planes"], np.float32).reshape(ch, n).T
            g = a["G"][i]
            g[0] = row["player"]
            g[1] = row["ply"] / self.meta["max_ply"]
            g[5] = l / max(1, row["n_actions"])
            a["M"][i, :l] = True
            src, dst, kind = [a[k][i, :l] for k in ("A_src", "A_dst", "A_type")]
            src.fill(-1)
            if lane == "chess":
                for j, mv in enumerate(legal):
                    src[j], dst[j], kind[j] = decode_chess_action(mv, row["player"])[:3]
            elif lane == "gravity_connect4":
                r, c = self.dev["E"]
                empty = (np.abs(x[:, 0]) + np.abs(x[:, 1]) <= 0.5).reshape(r, c)
                for j, mv in enumerate(legal):
                    col = mv % c
                    dst[j] = int(empty[:, col].argmax()) * c + col
                kind.fill(1)
            else:
                dst[:] = legal
                passed = dst >= n
                kind[:] = passed * 7
                dst[passed] = -1
        for k, host in self.cpu.items():
            self.dev[k].copy_(host, non_blocking=True)

    def run(self, rows, mode):
        if (
            mode == "fast"
            and len(rows) <= B
            and all(len(a["legal"]) <= self.L for a in rows)
        ):
            self.pack(rows)
            self.graph.replay()
            return self.output[: len(rows)].cpu().numpy()
        if mode == "fast":
            self.fallback += 1
        return predict(self.net, batch(rows)).cpu().numpy()


def numbers(ms):
    return dict(
        n=len(ms),
        mean_ms=float(np.mean(ms)),
        p50_ms=float(np.median(ms)),
        p95_ms=float(np.percentile(ms, 95)),
        over8=sum(float(t) > 8 for t in ms),
    )


def parity(w, items):
    errors = [0.0, 0.0]
    timings = {}
    # Includes host pack, inference and returning values to host. Excludes wire encoding.
    for b in (1, B):
        table = {mode: [] for mode in MODES}
        for i in range(14):
            j = (i * b) % len(items)
            rows = (items + items)[j : j + b]
            out = {}
            for mode in MODES if i % 2 == 0 else MODES[::-1]:
                start = time.perf_counter()
                out[mode] = w.run(rows, mode)
                ms = (time.perf_counter() - start) * 1e3
                if i >= 2:
                    table[mode].append(ms)
            for idx, row in enumerate(rows):
                m = 1 + len(row["legal"])
                v = out["classic"][idx, :m]
                z = out["fast"][idx, :m]
                assert np.isfinite(z).all() and np.isfinite(v).all()
                errors[0] = max(errors[0], float(abs(v[0] - z[0])))
                errors[1] = max(errors[1], float(abs(v[1:] - z[1:]).max()))
                assert abs(float(z[1:].sum()) - 1.0) < 1e-5
        timings[b] = {k: numbers(v) for k, v in table.items()}
    assert max(errors) <= 1e-4, (w.lane, errors)
    return dict(
        heldout=len(items),
        max_abs_value=errors[0],
        max_abs_policy=errors[1],
        timings=timings,
        oversize_fallbacks=w.fallback,
    )


def encode(obj):
    return (json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n").encode()


def arena(w, mode, seed, key):
    lane = w.lane
    obs = OLD / "exp_b_observers166" / f"obs_lofgo_no_{FAMILY[lane]}_plastic_ctm.bin"
    lat = []
    before = w.fallback
    with (
        tempfile.TemporaryDirectory(dir="/tmp") as td,
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        selectors.DefaultSelector() as mux,
    ):
        path = str(Path(td) / "eval.sock")
        server.bind(path)
        server.listen(4)
        mux.register(server, selectors.EVENT_READ)
        cmd = f"{sys.executable} -B {Path(__file__).resolve()} bridge {path}"
        args = [
            "arena",
            lane,
            2,
            seed,
            8000,
            "signed_switch",
            "plastic_ctm",
            obs,
            cmd,
            "fixed",
            "stat",
            "none",
            cmd,
        ]
        outbuf, errbuf = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        proc = subprocess.Popen(
            [BIN, "--coevol166", *map(str, args)], stdout=outbuf, stderr=errbuf
        )
        deadline = time.monotonic() + 180
        try:
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError(lane)
                for entry, _ in mux.select(0.05):
                    peer = entry.fileobj
                    if peer is server:
                        c, _ = server.accept()
                        c.sendall(encode(dict(weights_digest=key)))
                        mux.register(c, selectors.EVENT_READ, bytearray())
                        continue
                    chunk = peer.recv(262144)
                    if not chunk:
                        mux.unregister(peer)
                        peer.close()
                        continue
                    buf = entry.data
                    buf.extend(chunk)
                    if not buf.endswith(b"\n"):
                        continue
                    # One request in flight per bridge.
                    start = time.perf_counter()
                    request = json.loads(buf)
                    buf.clear()
                    if request.get("cmd") == "quit":
                        mux.unregister(peer)
                        peer.close()
                        continue
                    assert request.get("cmd") == "eval_batch"
                    items = request["items"]
                    rows = [a for a in items if a["legal"]]
                    vals = iter(w.run(rows, mode)) if rows else iter(())
                    results = []
                    for a in items:
                        if not a["legal"]:
                            results.append(dict(value=0.0, policy=[]))
                        else:
                            vec = next(vals)
                            results.append(
                                dict(
                                    value=float(vec[0]),
                                    policy=list(
                                        zip(
                                            a["legal"],
                                            vec[1 : 1 + len(a["legal"])].tolist(),
                                        )
                                    ),
                                )
                            )
                    peer.sendall(encode(dict(weights_digest=key, results=results)))
                    lat.append(1000 * (time.perf_counter() - start))
            proc.wait(timeout=5)
            outbuf.seek(0)
            errbuf.seek(0)
            stdout, stderr = outbuf.read(), errbuf.read()
            if proc.returncode or b"Traceback" in stderr:
                raise RuntimeError(stderr.decode()[-2500:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            outbuf.close()
            errbuf.close()
            for entry in list(mux.get_map().values()):
                if entry.fileobj is not server:
                    entry.fileobj.close()
    r = json.loads(stdout)
    assert r["games"] == 4 and r["gpu_a"]["calls"] and r["gpu_b"]["calls"]
    assert len(lat) == r["gpu_a"]["calls"] + r["gpu_b"]["calls"]
    mean = {side: r["wall_" + side + "_ms"] / r["moves_" + side] for side in "ab"}
    return dict(
        seed=seed,
        observer=digest(obs),
        service=numbers(lat),
        ms_per_move=mean,
        mean_within_8ms={k: v <= 8 for k, v in mean.items()},
        oversize_fallbacks=w.fallback - before,
        **r,
    )


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = make(True)
    net.load_state_dict(torch.load(CKPT, weights_only=True, map_location="cuda"))
    net.eval()
    out = dict(
        model=digest(CKPT),
        binary=digest(BIN),
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        budget_us=8000,
        scope="same checkpoint; timing by arm includes GPU pipe; per-move deadline distribution unavailable in aggregate arena",
        lanes={},
    )
    key = int(out["model"][:16], 16)
    with torch.inference_mode():
        for i, lane in enumerate(FAMILY):
            items = held(lane)
            w = Worker(net, lane, items[0])
            record = dict(parity=parity(w, items))
            print(
                lane,
                "parity",
                record["parity"]["max_abs_value"],
                record["parity"]["max_abs_policy"],
                flush=True,
            )
            for mode in MODES if i % 2 == 0 else MODES[::-1]:
                row = arena(w, mode, 169700 + i, key)
                record[mode] = row
                print(
                    lane,
                    mode,
                    row["ms_per_move"],
                    row["wins_a"],
                    row["losses_a"],
                    row["censored_in_draws"],
                    flush=True,
                )
            out["lanes"][lane] = record
            out["peak_reserved_MiB"] = torch.cuda.max_memory_reserved() / 2**20
            (
                D / ("buffer_infer.json" if "Q169_BIN" in os.environ else "infer.json")
            ).write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
            del w


if __name__ == "__main__":
    main()
