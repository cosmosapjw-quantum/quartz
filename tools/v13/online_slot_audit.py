"""Verify exact regret against virgin endpoints and meter the filled rows and hits."""

from pathlib import Path
from collections import Counter
import json
import sys
from . import online_slot as s
from .dev_replay import DEV, digest, require

HISTORY = "fdf96243c1dea214f8aff1ada53ee6757434ddd563d2b3701a74265e8e77dfc8"


def verify(row, tag, seed, base, case):
    values = dict(zip(case["legal"], case["values"], strict=True))
    reference = row["none"]
    n = s.charge(reference, tag)
    require(
        all(reference[k] == base[k] for k in ("work", "actual", "keys")),
        "reference drift",
    )
    first = reference["actual"]["chosen_idx"]
    require(row["coverage"]["trace"]["pool"] == row["random"]["trace"]["pool"], "pool")
    out = {}
    for mode in s.MODES:
        z = row[mode]
        r = z["trace"]
        require(
            z["seed"] == r["seed"] == seed
            and z["mode"] == r["mode"] == mode
            and z["tag"] == tag,
            "trajectory",
        )
        s.audit_pick(r, n)
        count = s.charge(z, tag)
        picks = r["picks"]
        hit = r["hits"]
        require(
            count == n + len(picks)
            and z["keys"][0][:n] == reference["keys"][0]
            and z["work"]["slots"] == reference["work"]["slots"],
            "prefix",
        )
        require(
            z["actual"]["sims_total"] == reference["actual"]["sims_total"], "length"
        )
        chosen = z["actual"]["chosen_idx"]
        delta = values[chosen] - values[first]
        out[mode] = dict(
            loss=max(values.values()) - values[chosen],
            changed=int(chosen != first),
            help=int(delta > 0),
            harm=int(delta < 0),
            gain=delta,
            calls=1,
            rows=count,
            slots=z["work"]["slots"],
            sims=z["actual"]["sims_total"],
            extra=len(picks),
            used=sum(j > 0 for j in hit),
            hits=sum(hit),
            rtt_ns=z["rtt"],
            worker_ns=z["timing"][0][0],
            eligible=int(bool(picks)),
            partial=int(0 < len(picks) < len(r["pool"])),
            distinct_parents=len({r["pool"][q][0] for q in picks}),
        )
    a, b = row["coverage"], row["random"]
    require(a["work"] == b["work"], "matched occupancy")
    if set(a["trace"]["picks"]) == set(b["trace"]["picks"]):
        require(set(a["keys"][0]) == set(b["keys"][0]), "draw consistency")
    return out


def check_lane(dest, model, k, meta, prior, cases):
    stem = model + "-" + k
    file = dest / (stem + ".jsonl")
    prev = s.r.p.ROOT / "replica/records" / file.name
    trace = dest / (stem + "-trace.jsonl")
    require(
        digest(file) == meta["raw"]
        and digest(trace) == meta["trace"]
        and digest(prev) == prior["raw"]
        and meta["observer"] == prior["observer"],
        "provenance",
    )
    old = list(map(json.loads, prev.read_text().splitlines()))
    events = {}
    for z, m in zip(
        map(json.loads, file.read_text().splitlines()),
        map(json.loads, trace.read_text().splitlines()),
        strict=True,
    ):
        key = (z["i"], z["tag"], z["mode"])
        require(key not in events, "duplicate")
        events[key] = dict(z, trace=m)
    require(len(events) == 1536 and len(cases) == 256, "population")
    totals = {tag: {m: Counter() for m in s.MODES} for tag in s.HORIZONS}
    for i, (case, ref) in enumerate(zip(cases, old, strict=True)):
        seed = 5401000 + 1000 * s.LANES.index(k) + i
        require(seed == ref["seed"] and i == ref["i"], "seed")
        for mode in s.MODES:
            a, b = [events[i, tag, mode] for tag in s.HORIZONS]
            require(
                a["keys"] == b["keys"]
                and all(
                    a["trace"][key] == b["trace"][key] for key in ("pool", "picks")
                ),
                "horizon drift",
            )
        for tag in s.HORIZONS:
            z = verify(
                {m: events[i, tag, m] for m in s.MODES}, tag, seed, ref[tag], case
            )
            for m in s.MODES:
                totals[tag][m].update(z[m])
    return totals


def analyze(dest):
    info = json.loads((dest / "manifest.json").read_text())
    prev = s.r.p.ROOT / "replica/endpoints.json"
    require(
        digest(prev) == HISTORY
        and info["panel"] == digest(s.r.PANEL) == s.r.PIN
        and info["protocol"] == s.PROTOCOL,
        "panel",
    )
    require(
        info["source"] == digest(Path(s.__file__))
        and info["patch"] == digest(Path(s.__file__).with_suffix(".patch")),
        "code",
    )
    hist = json.loads(prev.read_text())
    require(info["baseline"] == hist["binary"] == s.BASE, "base")
    result = dict(
        **DEV, source=digest(Path(__file__)), meta=info, prior=HISTORY, results={}
    )
    panel = list(map(json.loads, s.r.PANEL.read_text().splitlines()))
    for m in s.MODELS:
        manifest = info["models"][m]
        prev_model = hist["models"][m]
        require(manifest["checkpoint"] == prev_model["checkpoint"], "model")
        lanes = {
            k: check_lane(
                dest,
                m,
                k,
                manifest["lanes"][k],
                prev_model["lanes"][k],
                [z for z in panel if z["lane"] == k],
            )
            for k in s.LANES
        }
        totals = {}
        for tag in s.HORIZONS:
            totals[tag] = {}
            for mode in s.MODES:
                y = Counter()
                for data in lanes.values():
                    y.update(data[tag][mode])
                require(
                    y["calls"] == 1280
                    and y["slots"] == 15360
                    and y["sims"] == (55776 if tag == "short" else 179312),
                    "charges",
                )
                totals[tag][mode] = y
        result["results"][m] = dict(total=totals, lanes=lanes)
    result["direction"] = all(
        z["total"]["long"]["coverage"]["loss"]
        < min(z["total"]["long"][q]["loss"] for q in ("none", "random"))
        for z in result["results"].values()
    )
    return result


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, allow_nan=False))
