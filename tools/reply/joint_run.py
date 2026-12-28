"""Refit the same native gate on joint loss, using only the original calibration."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import time

from shadow import f32


def joint(rows):
    bins = [dict(n=0, flips=0, sum=0.) for _ in range(13)]
    for _, actions in rows:
        w = [f32(a['w']) for a in actions]
        incumbent = max(range(len(w)), key=w.__getitem__)
        adjusted = [min(x, f32(a['proposed'])) if a['total'] > 4 else x
                    for x, a in zip(w, actions)]
        for i, a in enumerate(actions):
            if a['total'] <= 4:
                continue
            loss = max(adjusted) - adjusted[i] if i == incumbent else 0.
            c = a['c']
            for k in (0, 1 + c, 5 + 2*c + (a['j'] != 4)):
                bins[k]['n'] += 1
                bins[k]['flips'] += int(loss > 0.)
                bins[k]['sum'] += loss
    return dict(all=bins[0], coarse=bins[1:5], fine=bins[5:])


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
    random.Random(904571).shuffle(jobs)
    for g, s, key in jobs:
        name = f'{g}-{s}'
        net = tables/(name+'.table')
        assert hashlib.sha256(net.read_bytes()).hexdigest() == key
        fit = (base/(name+'-fit.json')).read_bytes()
        gate = dst/(name+'-gate.json')
        begin, cpu0 = time.monotonic_ns(), time.process_time_ns()
        rec = json.loads(fit)
        gate.write_text(json.dumps(joint(rec['examples']))+'\n')
        cost = dict(cpu=time.process_time_ns()-cpu0, wall=time.monotonic_ns()-begin)
        (dst/(name+'-cost.json')).write_text(json.dumps(cost)+'\n')
        for action, offset, n, tag, args in [
                ('arena', 9101000, 6, '-7000', ['7000']),
                ('audit', 11101000, 128, '-reference', [])]:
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
