"""Recalibrate four exact batch sizes, then assess on disjoint boards."""
import argparse
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import torch

from .clipr_graph_check import (
    ENGINE, MODEL, FULL, SELECTIVE, clock, deck, g, live, pattern, require, summarize
)


def choose_sizes(counts, slots):
    if (type(slots) is not int or not 0 < slots <= len(FULL)
            or any(type(k) is not int or k not in FULL or type(n) is not int or n <= 0
                   for k, n in counts.items())):
        raise ValueError("expected positive counts on supported batch sizes")
    return tuple(sorted(sorted(counts, key=lambda k: (-counts[k], k))[:slots]))


def key(seq):
    return tuple(sorted(seq[::2])), tuple(sorted(seq[1::2]))


def follow_up():
    rng = random.Random(9171228)
    seen = {key(p) for p, _, _ in deck()}
    unique = {}
    for ply in range(5):
        for path in permutations(range(9), ply):
            if key(path) not in seen:
                unique.setdefault(key(path), path)
    trials = rng.sample(list(unique.values()), 128)
    return [(list(p), 9172000+i, rng.sample(range(4),4)) for i,p in enumerate(trials)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    first = Path(__file__).with_name("clipr_graph.json.gz")
    source = json.load(gzip.open(first))
    require(summarize(source)==source["summary"],"calibration drift")
    counts = {int(k):v for k,v in source["live"]["counters"][0]["batches"].items()}
    start = clock()
    chosen = choose_sizes(counts, 4)
    fit_ns = clock()-start
    choices = ((), SELECTIVE, chosen, FULL)
    meta = dict(calibration=sha256(first.read_bytes()).hexdigest(), chosen=list(chosen))
    if args.verify:
        obj = json.load(gzip.open(args.output))
        require(all(obj[k]==v for k,v in meta.items()), "source")
    else:
        g.configure_deterministic_runtime(120741,use_cuda=True)
        torch.set_num_threads(1)
        obj = dict(engine=sha256(args.binary.read_bytes()).hexdigest(),
                   weights=g.sha256_file(args.weights), torch=str(torch.__version__),
                   device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                   fit_ns=fit_ns, **meta)
        require(obj["engine"]==ENGINE and obj["weights"]==MODEL,"wrong inputs")
        pattern(args.weights)
        obj["live"] = live(args.binary, args.weights, choices, follow_up)
    report = summarize(obj, choices, follow_up, ["eager","selective","calibrated","full"])
    require(obj["fit_ns"]>0,"selector time")
    totals = report["warm_plus_capture_ms"].copy()
    totals[2] += obj["fit_ns"]/1e6
    report["with_fit_ms"] = totals
    if args.verify:
        require(report==obj["summary"], "summary drift")
    else:
        obj["summary"] = report
        with gzip.open(args.output,"xt") as f:
            json.dump(obj,f,separators=(",",":"),allow_nan=False)
    print(json.dumps({k:v for k,v in obj.items() if k!="live"},indent=2))


if __name__=="__main__":
    main()
