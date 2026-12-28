"""Optimize coupled choices over a finite observation class. No engine modification."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'reply'))
import numpy as np
import json
from shadow import f32


def fit_policy(examples):
    W = np.full((len(examples),4),-np.inf)
    V = W.copy()
    key = np.full(W.shape,8,dtype=int)
    for i,(_,v) in enumerate(examples):
        for j,a in enumerate(v):
            W[i,j] = V[i,j] = f32(a['w'])
            if a['total']>4:
                key[i,j]=2*a['c']+int(a['j']!=4)
                V[i,j]=min(W[i,j], f32(a['proposed']))
    bits=(np.arange(256)[:,None]>>np.arange(9))&1
    take=bits[:,key].astype(bool)
    opened=take|bits[:,np.where(key==8,8,key^1)].astype(bool)
    n=take.sum((1,2))
    r=opened.sum((1,2))
    u=np.where(take,V,W)
    best=W.argmax(1)
    q=np.arange(len(W))
    a=np.where(u[:,q,best]==u.max(2),best,u.argmax(2))
    loss=(V.max(1)-V[q,a]).sum(1)
    feasible=np.flatnonzero(2*n<=int((key!=8).sum()))
    m=int(min(feasible,key=lambda i:(loss[i],n[i],r[i],i)))
    return dict(mask=m,loss=float(loss[m]),direct=float(loss[0]),
                admitted=int(n[m]),inspected=int(r[m]),eligible=int((key!=8).sum()),
                feasible=len(feasible))


def compile_mask(m):
    # Native comparisons are mean(coarse) > base/2 and mean(fine) > base.
    # Algebraic coefficients encode a truth table. They are not observations.
    def row(x):
        return dict(n=16,sum=16*int(x),flips=0)
    return dict(all=dict(n=2,sum=1,flips=0),
                coarse=[row(bool((m>>(2*i))&3)) for i in range(4)],
                fine=[row((m>>i)&1) for i in range(8)])

import gzip, hashlib, os, time, random, subprocess as sp

def run(binary, tables, base, dst):
    binary, tables, base, dst = map(Path, (binary, tables, base, dst))
    dst.mkdir(exist_ok=False)
    cpu = sorted(os.sched_getaffinity(0))
    env = json.loads((base/'env.json').read_text())
    assert len(cpu) == 1 and cpu == env['cpu']
    env['binary'] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (dst/'env.json').write_text(json.dumps(env, indent=2)+'\n')
    with gzip.open(Path(__file__).resolve().parents[1]/'depth/evidence/fits.jsonl.gz') as f:
        jobs = [(r['game'], r['seed'], r['model']) for r in map(json.loads, f)]
    assert len(jobs) == 16
    random.Random(626321).shuffle(jobs)
    for g, s, key in jobs:
        name = f'{g}-{s}'
        net = tables/(name+'.table')
        assert hashlib.sha256(net.read_bytes()).hexdigest() == key
        fit = (base/(name+'-fit.json')).read_bytes()
        gate = dst/(name+'-gate.json')
        begin, cpu0 = time.monotonic_ns(), time.process_time_ns()
        rec = json.loads(fit)
        training = fit_policy(rec['examples'])
        gate.write_text(json.dumps(compile_mask(training['mask']))+'\n')
        cost = dict(cpu=time.process_time_ns()-cpu0, wall=time.monotonic_ns()-begin)
        (dst/(name+'-cost.json')).write_text(json.dumps(dict(cost,training=training))+'\n')
        for action, offset, n, tag, args in [
                ('arena', 15101000, 6, '-7000', ['7000']),
                ('audit', 17101000, 128, '-reference', [])]:
            p = dst/(name+tag+'.jsonl')
            with p.open('xb') as f:
                sp.run([binary, '--depth-study', 'reply-'+action, g,
                        str(offset+1000*(s-291201)), str(n), net, gate, *args],
                       check=True, stdout=f)
            assert len(p.read_bytes().splitlines()) == (36 if action == 'arena' else 128)
            p.with_suffix('.jsonl.gz').write_bytes(gzip.compress(p.read_bytes(), mtime=0))
            print(name, action, 'ready', flush=True)
    print('complete', flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
