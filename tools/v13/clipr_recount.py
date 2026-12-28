"""Independent, standard-library-only audit of the paired move records."""
import gzip
import json
import math
import statistics
import sys
from pathlib import Path


def audit(data):
    records = data["live"]["records"]
    is_followup = "calibration" in data
    size, count, start = (128,4,9172000) if is_followup else (384,3,9072000)
    if len(records) != size or not data["live"]["closed"]:
        raise ValueError("missing calls or unclosed sessions")
    states = set()
    times = [[] for _ in range(count)]
    for i, (path, seed, order, calls) in enumerate(records):
        if not (len(path)<=4 and len(set(path))==len(path) and set(path)<=set(range(9))
                and seed==start+i and sorted(order)==list(range(count)) and len(calls)==count):
            raise ValueError("schedule")
        states.add((frozenset(path[::2]),frozenset(path[1::2])))
        for j, (move, value, simulations, blocks, visits, ns) in enumerate(calls):
            if move in path or move not in range(9) or not -1<=value<=1 or ns<=0:
                raise ValueError("answer")
            if not (0<=simulations<=64 and 0<=blocks<=4):
                raise ValueError("work")
            if ((move,simulations,blocks,visits)!=(calls[0][0],*calls[0][2:5])
                    or abs(value-calls[0][1])>1e-6):
                raise ValueError("conflicting result")
            times[j].append(ns)
    if len(states)!=size:
        raise ValueError("duplicates")
    row = data["summary"]
    for j, v in enumerate(times):
        for k,z in [("mean_ms",statistics.mean(v)), ("median_ms",statistics.median(v)),
                    ("warm_plus_capture_ms",sum(v)+data["live"]["counters"][j]["capture_ns"])]:
            if not math.isclose(row[k][j], z/1e6,rel_tol=1e-10):
                raise ValueError(k)
    if is_followup:
        from hashlib import sha256
        first = Path(__file__).with_name("clipr_graph.json.gz")
        if sha256(first.read_bytes()).hexdigest()!=data["calibration"]:
            raise ValueError("calibration")
        prior = json.load(gzip.open(first))["live"]
        shared = {(frozenset(p[::2]),frozenset(p[1::2])) for p,*_ in prior["records"]} & states
        counts = prior["counters"][0]["batches"]
        best = sorted(map(int,sorted(counts, key=lambda k: -counts[k])[:4]))
        if shared or best!=data["chosen"]:
            raise ValueError("overlap or wrong slot choice")
        for j,val in enumerate(row["with_fit_ms"]):
            target = row["warm_plus_capture_ms"][j]+(data["fit_ns"]/1e6 if j==2 else 0)
            if val!=target:
                raise ValueError("selector accounting")
        return dict(states=len(states),calls=sum(map(len,times)),means_ns=[statistics.mean(v) for v in times])
    if [o["shape"] for o in data["larger"]]!=[7,15]:
        raise ValueError("geometry")
    for obs in [data["pattern"], *data["larger"]]:
        if not (obs["stats"]["eager"] and obs["stats"]["replay"] and
                0<=obs["max_abs"]<=1e-6 and obs["n"]>0):
            raise ValueError("output contract")
    return dict(states=len(states),calls=sum(map(len,times)),means_ns=[statistics.mean(v) for v in times])


if __name__=="__main__":
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name("clipr_graph.json.gz")
    print(json.dumps(audit(json.load(gzip.open(path))),sort_keys=True))
