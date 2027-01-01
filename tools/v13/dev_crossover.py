"""Cross the two pinned binaries, server roles and instrumentation on all old M02 requests."""

from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile

from . import dev_latency as lat
from . import dev_replay as d

BASE = d.OUT / "p01"
DATA = Path(__file__).resolve().parents[2] / "docs/research/quartz-v13-dev-20261230"
VERSIONS = ("before", "after")


def summary(rows, reference):
    key = lambda r: (
        r["model"],
        r["lane"],
        r["arm"],
        r["j"],
        d.fingerprint(r["request"]),
    )
    target = Counter(key(r) for r in reference)
    late = Counter(key(r) for r in reference if r["rtt_ns"] > 8000000)
    d.require(
        len(target) == 144 and set(target.values()) == {2} and sum(late.values()) == 35,
        "reference",
    )
    counts = defaultdict(Counter)
    events = []
    bycell = defaultdict(list)
    for r in rows:
        k = key(r)
        version = r["version"]
        counts[k][version, r["traced"], r["server"]] += 1
        bycell[version, r["traced"]].append(r)
        if r["rtt_ns"] > 8000000:
            events.append(
                dict(
                    model=r["model"],
                    lane=r["lane"],
                    arm=r["arm"],
                    j=r["j"],
                    version=version,
                    server=r["server"],
                    clock_ns=r["rtt_ns"],
                    earlier_late=late[k] > 0,
                    traced=r["traced"],
                    parts=r.get("parts"),
                    server_ms=r["response"]["request_wall_ms"],
                    search_ms=r["response"]["wall_ms"],
                )
            )
    cells = Counter(
        {(v, t, s): 2 for v in VERSIONS for t in (True, False) for s in (0, 1)}
    )
    d.require(
        set(counts) == set(target) and all(c == cells for c in counts.values()),
        "unbalanced versions",
    )
    paired = []
    for i in range(0, len(rows), 4):
        g = rows[i : i + 4]
        d.require(
            len({key(r) for r in g}) == 1
            and [r["version"] for r in g]
            in (
                ["after", "before", "before", "after"],
                ["before", "after", "after", "before"],
            ),
            "version order",
        )
        paired.append(
            sum(r["rtt_ns"] * (1 if r["version"] == "after" else -1) for r in g) / 2
        )
    return dict(
        requests=len(rows),
        historical_late_requests=sum(late.values()),
        historical_late_keys=len(late),
        paired_after_minus_before_ns=lat.stats(paired),
        cells={
            v + "_" + ("on" if t else "off"): dict(
                **lat.stats([r["rtt_ns"] for r in a]),
                late=sum(r["rtt_ns"] > 8000000 for r in a),
                earlier_late_keys_overruns=sum(
                    r["rtt_ns"] > 8000000 and key(r) in late for r in a
                ),
            )
            for (v, t), a in bycell.items()
        },
        events=events,
    )


def main():
    paths = (BASE / "tactical/release-prev", d.BUILT)
    hashes = [
        json.loads((DATA / f).read_text())[k]
        for f, k in (("latency.json", "binary"), ("post_patch.json", "binary_sha256"))
    ]
    ref = BASE / "tactical/gpu/pairs.jsonl"
    d.require(
        d.digest(ref)
        == json.loads((DATA / "post_patch.json").read_text())["pairs_sha256"],
        "raw",
    )
    reference = [
        r for r in map(json.loads, ref.read_text().splitlines()) if r["clock"] == "wall"
    ]
    d.require(
        [d.digest(p) for p in paths] == hashes
        and d.digest(d.BIN) == d.BINARY
        and not any(
            os.getenv(k) for k in ("QUARTZ_DEV_LATENCY_LOG", "QUARTZ_V12_BLOCK_LOG")
        ),
        "assets",
    )
    root = BASE / "crossover"
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=root))
    print(out, flush=True)
    inv = d.load_assets()
    rows = []
    with d.lease(), (out / "requests.jsonl").open("x") as stream:
        from .worker_v13 import load_checkpoint_file
        import torch

        d.require(torch.cuda.is_available(), "CUDA")
        for idx, model in enumerate(d.MODELS):
            shared = load_checkpoint_file(d.ASSETS / "models" / d.MODELS[model])
            for li, lane in enumerate(d.GAMES):
                for k in range(4):
                    swap = (idx + li + k // 2) % 2
                    bins = paths[::-1] if swap else paths
                    group = lat.one_lane(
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
        binaries=hashes,
        gpu=torch.cuda.get_device_name(),
        reference=d.digest(ref),
        distinct=d.audit_positions(rows),
        joined=d.digest(out / "joined.jsonl"),
        **summary(rows, reference),
    )
    (out / "crossover.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["cells"], flush=True)


if __name__ == "__main__":
    main()
