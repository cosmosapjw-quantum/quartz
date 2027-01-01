"""Opt-in wall-clock instrumentation, paired crossover on historical M02 requests only."""

from __future__ import annotations
import json
import math
import os
import tempfile
from statistics import median

from . import dev_replay as d

STAGES = (
    "input",
    "to_formatter",
    "base_json",
    "api_and_policy",
    "stringify",
    "return_path",
    "write",
    "flush",
    "client_tail",
)
OUTPUT = d.OUT / "p01/latency"


def decompose(row, event):
    """Writer and reader can overlap. Keep the final signed residual, never clip."""
    d.require(
        event["ok"]
        and event["move_seq"] == row["move_seq"]
        and event["wire_bytes"] == row["bytes"],
        "trace alignment",
    )
    times = [
        row["t_send_mono_ns"],
        event["read_ns"],
        *event["format_ns"],
        event["start_write_ns"],
        event["after_write_ns"],
        event["after_flush_ns"],
        row["t_recv_mono_ns"],
    ]
    d.require(
        len(times) == 10
        and all(type(t) is int and t > 0 for t in times)
        and times[:-1] == sorted(times[:-1])
        and times[-1] >= times[-4],
        "clock inversion",
    )
    parts = {k: b - a for k, a, b in zip(STAGES, times, times[1:])}
    d.require(sum(parts.values()) == row["rtt_ns"], "nonclosing RTT")
    return parts


def stats(values):
    xs = sorted(values)
    return dict(
        n=len(xs),
        median=median(xs),
        p95=xs[math.ceil(19 * len(xs) / 20) - 1],
        maximum=xs[-1],
    )


def one_lane(out, model, shared, idx, lane, li, pass_id, inv, stream, *, binaries=None):
    from .arena_adapter import PairedArenaSession

    trace = out / f"{model}-{lane}-{pass_id}.jsonl"
    observer = f"obs_lofgo_no_{d.GAMES[lane]}_plastic_ctm.bin"
    tracing = (idx + li + pass_id) % 2
    env = [{}, {}]
    env[tracing] = {"QUARTZ_DEV_LATENCY_LOG": str(trace)}
    rc, ref = (d.BUILT, d.BUILT) if binaries is None else binaries
    sess = PairedArenaSession(
        lane=lane,
        rc_bin=rc,
        ref_bin=ref,
        ref_protocol="v13",
        rc_env=env[0],
        ref_env=env[1],
        warmup_requests=0,
        ckpt_path=d.ASSETS / "models" / d.MODELS[model],
        obs_path=d.ASSETS / "observers" / observer,
        shared_model=shared,
    )
    pending = []
    try:
        servers = (sess.rc_srv, sess.ref_srv)
        with d.ExitStack() as stack:
            sampler = d.PersistentServerV13(d.BIN)
            stack.callback(sampler.close)
            ops = sampler.send(
                dict(
                    cmd="sample_openings",
                    lane=lane,
                    n_pairs=4,
                    seed=2026122000 + 100 * idx + li,
                )
            )["response"]["openings"]
        d.require(len(ops) == 4, "incomplete input")
        n = [0, 0]

        def send(server, req):
            s = servers[server]
            d.require(
                s.send({"cmd": "configure_prod", "clear_cache": True})["response"][
                    "configured"
                ],
                "reset",
            )
            mv = s.send(req, timeout_ms=5000, keep_wire=True)
            n[server] += 1
            d.verify(
                req,
                mv["response"],
                inv["models"][d.MODELS[model]],
                inv["observers"][observer],
            )
            return mv

        for s in (0, 1):
            for w in range(4):
                send(s, d.request(lane, [], d.A, 9900 + w, True, "virtual"))
        for j, op in enumerate(ops):
            for arm in (d.A, d.B):
                order = (0, 1, 1, 0) if (j + (arm == d.B)) % 2 == 0 else (1, 0, 0, 1)
                req = d.request(lane, op["moves"], arm, 2026122050 + j, True, "wall")
                for slot, s in enumerate(order):
                    mv = send(s, req)
                    row = dict(
                        **d.DEV,
                        model=model,
                        lane=lane,
                        arm=arm,
                        pass_id=pass_id,
                        j=j,
                        slot=slot,
                        server=s,
                        traced=s == tracing,
                        move_seq=n[s],
                        request=req,
                        bytes=len(mv["response_wire"].encode()) + 1,
                        **{
                            k: mv[k]
                            for k in (
                                "response",
                                "rtt_ns",
                                "t_send_mono_ns",
                                "t_recv_mono_ns",
                                "ser_ns",
                                "parse_ns",
                            )
                        },
                    )
                    pending.append(row)
                    stream.write(d.encode(row) + "\n")
                    stream.flush()
    finally:
        sess.close()
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    d.require(
        len(events) == n[tracing]
        and all(x["move_seq"] == i + 1 for i, x in enumerate(events)),
        "partial trace",
    )
    for row in pending:
        if row["traced"]:
            row["parts"] = decompose(row, events[row["move_seq"] - 1])
    return pending


def analyze(rows):
    deltas = []
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        d.require(
            [r["traced"] for r in group]
            in ([True, False, False, True], [False, True, True, False])
            and len({d.fingerprint(r["request"]) for r in group}) == 1,
            "bad crossover",
        )
        deltas.append(sum((1 if r["traced"] else -1) * r["rtt_ns"] for r in group) / 2)
    traced = [r for r in rows if r["traced"]]
    return dict(
        paired_on_minus_off_ns=stats(deltas),
        stages_ns={k: stats([r["parts"][k] for r in traced]) for k in STAGES},
        reader_before_flush=sum(r["parts"]["client_tail"] < 0 for r in traced),
        total_ns={
            mode: stats([r["rtt_ns"] for r in rows if r["traced"] == flag])
            for mode, flag in (("on", True), ("off", False))
        },
        late=[
            dict(
                lane=r["lane"],
                model=r["model"],
                arm=r["arm"],
                j=r["j"],
                traced=r["traced"],
                rtt_ns=r["rtt_ns"],
                parts=r.get("parts"),
                server_ns=round(r["response"]["request_wall_ms"] * 1e6),
                search_ns=round(r["response"]["wall_ms"] * 1e6),
            )
            for r in rows
            if r["rtt_ns"] > 8_000_000
        ],
    )


def main():
    d.require(
        OUTPUT.resolve() == OUTPUT
        and not os.getenv("QUARTZ_DEV_LATENCY_LOG")
        and not os.getenv("QUARTZ_V12_BLOCK_LOG")
        and d.digest(d.BIN) == d.BINARY,
        "preflight",
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = d.Path(tempfile.mkdtemp(dir=OUTPUT))
    print(out, flush=True)
    raw = out / "requests.jsonl"
    report = dict(
        **d.DEV,
        status="INCOMPLETE",
        rc=d.BINARY,
        binary=d.digest(d.BUILT),
        rust=d.digest(d.Path("src/mcts_server.rs")),
        harness=d.digest(d.Path(__file__)),
    )
    rows = []
    try:
        inv = d.load_assets()
        with d.lease(), raw.open("x") as stream:
            from .worker_v13 import load_checkpoint_file
            import torch

            report.update(
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)
            )
            for idx, model in enumerate(d.MODELS):
                shared = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
                for li, lane in enumerate(d.GAMES):
                    for k in (0, 1):
                        rows.extend(
                            one_lane(out, model, shared, idx, lane, li, k, inv, stream)
                        )
                    print(model, lane, len(rows), flush=True)
                del shared
        d.require(
            len(rows) == 1152 and d.digest(d.BUILT) == report["binary"],
            "incomplete run",
        )
        report.update(
            requests_sha256=d.digest(raw),
            distinct=d.audit_positions(rows),
            events_sha256=d.fingerprint(
                {p.name: d.digest(p) for p in out.glob("*.jsonl")}
            ),
            all=analyze(rows),
            games={l: analyze([r for r in rows if r["lane"] == l]) for l in d.GAMES},
            status="DIAGNOSTIC_ONLY",
        )
        print(d.encode(report["all"])[:1450])
    finally:
        (out / "latency.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
