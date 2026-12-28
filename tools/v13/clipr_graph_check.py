"""Paired native engine and stock batch interface validation."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from clipr_net import quartz_gpu as g
from quartz.encoders import GomokuEncoder
from quartz.models_torch import AlphaZeroNet
from quartz.frozen_graph import FrozenPredictor
from quartz.torch_inference_runtime import run_model_batch
from .clipr_adapter import CliprLane, SELECTIVE, FULL, session, move

ENGINE = "5c1da2fcd75a913df0d5530deafc77d1de83ccef30b7791546bd4b0cea9fbad5"
MODEL = "f264d9466ab00da607e33b5f837bd49ee29112a2506746e144ae01218fe98044"
clock = time.monotonic_ns


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def deck():
    # No wins on prefixes of up to four moves.
    rng = random.Random(9071228)
    unique = {}
    for ply in range(5):
        for path in permutations(range(9), ply):
            unique.setdefault((tuple(sorted(path[::2])),tuple(sorted(path[1::2]))),path)
    trials = rng.sample(list(unique.values()), 384)
    return [(list(p),9072000+i,rng.sample(range(3),3)) for i,p in enumerate(trials)]


def pattern(weights):
    rng = random.Random(1083)
    lane = CliprLane(weights, sizes=SELECTIVE)
    errors = []
    with g.QuartzGpuWorker(weights,device="cuda:0",fast_forward=True,record_timings=False) as stock:
        for n in (1,3,4,5,6,8,16,17)*2:
            rows = []
            for _ in range(n):
                path = rng.sample(range(9),rng.randrange(5))
                b = [0]*9
                for i, m in enumerate(path):
                    b[m] = i%2+1
                legal = [i for i,x in enumerate(b) if not x]
                rng.shuffle(legal)
                rows.append(dict(player=1 if len(path)%2==0 else -1,
                    n_actions=9, legal=legal, planes=g.encode_mnk_tictactoe_planes(tuple(b),path)))
            expected = stock._run_batch(rows)[0]
            result = lane.run_rows(rows)[0]
            for r, (v, p), y in zip(rows, expected, result):
                k = len(r["legal"])
                errors.extend(np.abs(y[:k+1] - np.r_[v,p]).tolist())
    require(max(errors)<=1e-6,"masked output")
    return dict(n=len(errors), max_abs=max(errors), stats=lane.predictor.stats())


def larger(bs):
    rng = random.Random(87615 + bs)
    torch.manual_seed(1620 + bs)
    encoder = GomokuEncoder(bs)
    cfg = dict(filters=32,board=bs,ch=encoder.n_channels,blocks=2,actions=encoder.n_actions,vh=32)
    net = AlphaZeroNet(cfg).eval().to("cuda:0")
    p = FrozenPredictor(net,"cuda:0",(cfg["ch"],bs,bs),cfg["actions"],sizes=(1,4,8))
    diffs = []
    for n in (1,4,8,5)*3:
        boards = []
        for j in range(n):
            b = np.zeros(bs*bs, dtype=np.int8)
            path = rng.sample(range(bs*bs), rng.randrange(9))
            for i,m in enumerate(path):
                b[m] = 1-2*(i%2)
            boards.append(encoder.encode(b,(-1)**len(path)))
        x = np.stack(boards)
        with torch.inference_mode():
            logits, value = net(torch.from_numpy(x).cuda())
            expected = torch.softmax(logits,dim=-1).cpu().numpy(), value.cpu().numpy()
        result = run_model_batch(p,"cuda:0",x)
        for y,ref in zip(result,expected):
            diffs.extend(np.abs(y-ref).flatten().tolist())
    require(max(diffs)<=1e-6, "AlphaZero output")
    return dict(shape=bs, cfg=cfg, n=len(diffs), max_abs=max(diffs), stats=p.stats())


def one_call(w, s, path, seed):
    start = clock()
    cfg = s.send(dict(cmd="configure_prod",lane="tictactoe",clear_cache=True))["response"]
    response = move(w,s,path,seed)
    elapsed = clock()-start
    require(not cfg.get("error") and not response.get("late_dropped"), "late or cache error")
    m, z = response["move"], response["root_value"]
    require(m not in path and 0<=m<9 and abs(z)<=1,"move")
    visits = sorted(response["visit_probs"])
    require(all(i not in path and 0<=i<9 and 0<=p<=1 for i,p in visits),"visits")
    return [m,z,response["sims_total"],response["blocks"],visits,elapsed]


def live(binary, weights, choices=((),SELECTIVE,FULL), sample=deck):
    with ExitStack() as stack:
        sessions = [stack.enter_context(session(binary,weights,sizes=sizes))
                    for sizes in choices]
        paths = [Path(w.sock_path) for w,s in sessions]
        for i in range(10):
            for w,s in sessions:
                one_call(w,s,[],2800+i)
        before = [(w.worker.predictor.stats(),len(w.batch_sizes)) for w,s in sessions]
        records = []
        for path,seed,order in sample():
            calls = [None]*len(choices)
            for j in order:
                calls[j] = one_call(*sessions[j],path,seed)
            records.append([path,seed,order,calls])
        counters = []
        for (past,n),(w,s) in zip(before,sessions):
            stats = w.worker.predictor.stats()
            for k in ("replay","eager"):
                stats[k] = dict(Counter(stats[k])-Counter(past[k]))
            stats["batches"] = dict(Counter(w.batch_sizes[n:]))
            stats["expired"] = w.expired_skips
            stats["slow_drops"] = w.slow_peer_drops
            counters.append(stats)
    require(not any(p.exists() for p in paths),"socket leak")
    return dict(counters=counters, records=records, closed=True)


def summarize(obj, choices=((),SELECTIVE,FULL), sample=deck, labels=("eager","selective","full")):
    require(obj["engine"]==ENGINE and obj["weights"]==MODEL and obj["live"]["closed"],"identity")
    rows = obj["live"]["records"]
    require([tuple(r[:3]) for r in rows]==sample(),"paired states")
    changed = changed_visits = 0
    max_error = 0.
    for p,seed,order,records in rows:
        require(len(records)==len(choices),"arms")
        for m,z,s,b,visits,t in records:
            require(m not in p and 0<=m<9 and -1<=z<=1 and 0<=s<=64 and 0<=b<=4 and t>0,"work")
        for row in records[1:]:
            changed += int(row[0]!=records[0][0] or row[2:4]!=records[0][2:4])
            max_error = max(max_error,abs(records[0][1]-row[1]))
            changed_visits += int(row[4]!=records[0][4])
    t = np.array([[c[-1] for c in r[-1]] for r in rows])/1e6
    counters = obj["live"]["counters"]
    require(len(counters)==len(choices)==len(labels),"arm count")
    for i, stats in enumerate(counters):
        require(not stats["expired"] and not stats["slow_drops"],"expiry")
        require(sum(stats["batches"].values())>0 and
                Counter(stats["eager"])+Counter(stats["replay"])==Counter(stats["batches"]),"dispatch")
        require(all((int(k) in choices[i]) == (kind=="replay")
                    for kind in ("replay","eager") for k in stats[kind]),"incorrect route")
    require(counters[1]["eager"] and all(c["replay"] for c in counters[1:]),"exposure")
    require(not changed and not changed_visits and max_error<=1e-6,"non-preserving execution")
    setup = np.array([s["capture_ns"] for s in counters])/1e6
    savings = t.mean(axis=0)[0]-t.mean(axis=0)
    return dict(n=len(rows),arms=list(labels),changed=changed,
                changed_visits=changed_visits,max_abs_root=max_error,
                capture_ms=setup.tolist(), extra_bytes=[s["extra_allocated"] for s in counters],
                mean_ms=t.mean(axis=0).tolist(), median_ms=np.median(t,axis=0).tolist(),
                p90_ms=np.quantile(t,.90,axis=0).tolist(),
                warm_plus_capture_ms=(setup+t.sum(axis=0)).tolist(),
                break_even=[int(np.ceil(k/s)) if s>0 else None for k,s in zip(setup,savings)],
                graph_calls=[sum(s["replay"].values()) for s in counters],
                eager_calls=[sum(s["eager"].values()) for s in counters])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--weights",type=Path)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.verify:
        obj = json.load(gzip.open(args.output))
        require(summarize(obj)==obj["summary"],"summary drift")
    else:
        g.configure_deterministic_runtime(120741,use_cuda=True)
        torch.set_num_threads(1)
        obj = dict(engine=sha256(args.binary.read_bytes()).hexdigest(),
                   weights=g.sha256_file(args.weights),torch=str(torch.__version__),
                   device=torch.cuda.get_device_name(),cuda=torch.version.cuda)
        require(obj["engine"]==ENGINE and obj["weights"]==MODEL,"wrong inputs")
        obj["pattern"] = pattern(args.weights)
        obj["larger"] = [larger(b) for b in (7,15)]
        obj["live"] = live(args.binary,args.weights)
        obj["summary"] = summarize(obj)
        with gzip.open(args.output,"xt") as f:
            json.dump(obj,f,separators=(",",":"),allow_nan=False)
    print(json.dumps({k:v for k,v in obj.items() if k!="live"},indent=2))


if __name__=="__main__":
    main()
