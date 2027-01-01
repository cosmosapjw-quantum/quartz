"""Cross the two pinned binaries, server roles and instrumentation on the new M02-style development seeds."""

from collections import Counter

import json
import os
from pathlib import Path
import tempfile

from . import dev_latency as lat
from . import dev_replay as d

BASE = d.OUT / "p01"
DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"
VERSIONS = ("before", "after")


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
                    seed=4107000 + 100 * idx + li,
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
                req = d.request(lane, op["moves"], arm, 4109050 + j, True, "wall")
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
            row["parts"] = lat.decompose(row, events[row["move_seq"] - 1])
    return pending


def summary(rows, reference):
    def position(r):
        return (r["lane"], tuple(r["request"]["moves"]))

    def key(r):
        return (r["model"], r["lane"], r["arm"], r["j"], d.fingerprint(r["request"]))

    counts = Counter((key(r), r["server"], r["traced"], r["version"]) for r in rows)
    d.require(
        len(counts) == 144 * 8 and set(counts.values()) == {2} and len(rows) == 2304,
        "crossover coverage",
    )
    old = set(map(position, reference))
    new = set(map(position, rows))
    changed = 0
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        d.require(
            len(set(map(key, group))) == 1
            and [r["version"] for r in group]
            in (
                ["before", "after", "after", "before"],
                ["after", "before", "before", "after"],
            ),
            "ABBA",
        )
        changed += sum(
            group[h]["response"]["chosen_idx"] != group[h + 1]["response"]["chosen_idx"]
            for h in (0, 2)
        )
    groups = {}
    for arm in (d.A, d.B):
        for ver in VERSIONS:
            xs = [r for r in rows if r["arm"] == arm and r["version"] == ver]
            groups[ver + "_" + arm] = dict(
                untraced_n=sum(not r["traced"] for r in xs),
                untraced_late=sum(
                    r["rtt_ns"] > 8000000 and not r["traced"] for r in xs
                ),
                new_n=sum(position(r) not in old for r in xs),
                new_late=sum(
                    position(r) not in old and r["rtt_ns"] > 8000000 for r in xs
                ),
            )
    events = [
        dict(
            model=r["model"],
            arm=r["arm"],
            lane=r["lane"],
            version=r["version"],
            traced=r["traced"],
            rtt_ns=r["rtt_ns"],
            server=r["response"]["request_wall_ms"],
            search=r["response"]["wall_ms"],
        )
        for r in rows
        if r["rtt_ns"] > 8000000
    ]
    return dict(
        requests=len(rows),
        overlap=len(old & new),
        new_histories=len(new - old),
        changed_in_adjacent_pairs=changed,
        events=events,
        cells=groups,
        patch=d.digest(Path(__file__).with_name("jan_charge.patch")),
    )


def main():
    work = d.OUT / "jan01"
    stage = "Jan-fresh"
    paths = (
        Path(os.environ["BIN"]),
        Path(os.environ["JB"]) / "charge/target/release/mcts_demo",
    )
    hashes = list(map(d.digest, paths))
    d.require(
        hashes[0] == "d46b52639f6ecc89b15cd12a8c7c4fe599c6c06ca5ede8a8d7bab4522a73b2b1"
        and hashes[1] == (work / "charge/bin.sha256").read_text().split()[0]
        and not os.getenv("QUARTZ_TREE_PROBE"),
        "wrong binaries",
    )
    d.require(os.getenv("QUARTZ_DEV_CERTIFIED_DEFENSE") is None, "legacy benchmark")
    ref = work / "profile/tmpelp0ydsu/joined.jsonl"
    d.require(
        d.digest(ref)
        == "81b56112767bb2b15ea7f7a1c64a6676586d10a0d7ed96f2bf1e564e757495d6"
        and d.digest(d.BIN) == d.BINARY,
        "calibration drift",
    )
    reference = list(map(json.loads, ref.read_text().splitlines()))
    root = work / "charge"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root))
    print(out, flush=True)
    inv = d.load_assets()
    rows = []
    with (out / "requests.jsonl").open("x") as stream:
        from .worker_v13 import load_checkpoint_file
        import torch

        d.require(torch.cuda.is_available(), "CUDA")
        for idx, model in enumerate(d.MODELS):
            shared = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
            for li, lane in enumerate(d.GAMES):
                for k in range(4):
                    swap = (idx + li + k // 2) % 2
                    bins = paths[::-1] if swap else paths
                    group = one_lane(
                        out, model, shared, idx, lane, li, k, inv, stream, binaries=bins
                    )
                    for r in group:
                        r["version"] = VERSIONS[r["server"] ^ swap]
                    rows.extend(group)
                print(model, lane, len(rows), flush=True)
            del shared
    d.require(
        [d.digest(p) for p in paths] == hashes and len(rows) == 2304, "incomplete"
    )
    with (out / "joined.jsonl").open("x") as stream:
        for r in rows:
            stream.write(d.encode(r) + "\n")
    result = dict(
        **d.DEV,
        stage=stage,
        source=d.digest(Path(__file__)),
        binaries=hashes,
        gpu=torch.cuda.get_device_name(),
        reference=d.digest(ref),
        distinct=d.audit_positions(rows),
        joined=d.digest(out / "joined.jsonl"),
        **summary(rows, reference),
    )
    result["breakdown"] = {}
    for label in VERSIONS:
        for arm in (d.A, d.B):
            z = [r for r in rows if r["version"] == label and r["arm"] == arm]
            result["breakdown"][label + "_" + arm] = dict(
                rtt=lat.stats([r["rtt_ns"] for r in z]),
                over=sum(r["rtt_ns"] > 8000000 for r in z),
                server_over=sum(r["response"]["request_wall_ms"] > 8 for r in z),
                search_over=sum(r["response"]["wall_ms"] > 8 for r in z),
                sims=sum(r["response"]["sims_total"] for r in z),
                blocks=sum(r["response"]["blocks"] for r in z),
                gpu_blocks=sum(r["response"]["gpu_blocks"] for r in z),
            )
    print(result["breakdown"])
    (out / "crossover.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["cells"], flush=True)


if __name__ == "__main__":
    main()
