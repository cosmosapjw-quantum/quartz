#!/usr/bin/env python3
"""One integration verification for the audit computations and immutable sources."""
from pathlib import Path
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
import platform
import subprocess

D = Path(__file__).resolve().parent
SOURCE = Path('/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130/docs/research/quartz_origin103_anchor_20261201')

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def compatible(a, b):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        for k in a:
            compatible(a[k], b[k])
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b)
        for x, y in zip(a, b):
            compatible(x, y)
    elif type(a) is bool:
        assert a is b
    elif isinstance(a, (int, float)):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)

def main():
    source = json.loads((D/'SOURCE104.json').read_text())
    before = {p: sha(p) for p in source['input_sha256']}
    assert before == source['input_sha256']
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    commands = []
    for name, output, args in [
        ('statistical_audit104.py', 'STATISTICAL_AUDIT104.json', []),
        ('mechanism104.py', 'MECHANISM104.json', ['--docs', str(SOURCE)]),
    ]:
        argv = ['python3', str(D/name), *args]
        p = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=90)
        assert p.returncode == 0, (argv, p.stderr)
        fresh = json.loads(p.stdout)
        compatible(fresh, json.loads((D/output).read_text()))
        commands.append(dict(argv=argv,exit_code=p.returncode,script_sha256=sha(D/name),
                             output_sha256=sha(D/output),comparison='canonical keys and numerical tolerance 1e-12'))
    stats = json.loads((D/'STATISTICAL_AUDIT104.json').read_text())
    exp = stats['exposure']
    calls = sum(v['physical_own_calls'] for v in exp['strata'].values())
    assert calls == 73 and exp['parent_game_count'] == 120
    headroom = .01*calls/exp['parent_game_count']
    bb = [(1-(1-q)**(1/19))/3 for q in [.025,.975]]
    assert all(abs(x-y)<1e-14 for x,y in zip(bb,[.0004438762680598076,.05882230393565513]))
    assert abs(.95**20-.35848592240854223)<1e-14
    # Finite moment-bound check, including certified mean-error and variance slack.
    cases, robust = 0, 0
    for vals in itertools.combinations(range(-2,3),3):
        for weights in itertools.product(range(1,4),repeat=3):
            den = sum(weights)
            m = sum(Fraction(w*x,den) for w,x in zip(weights,vals))
            v = sum(Fraction(w,den)*(x-m)**2 for w,x in zip(weights,vals))
            evsi = sum(Fraction(w*max(x,0),den) for w,x in zip(weights,vals))-max(m,0)
            upper = (math.sqrt(float(m*m+v))-abs(float(m)))/2
            assert float(evsi) <= upper+1e-14 and evsi >= 0
            cases += 1
            for eps in [0.,.1,.5]:
                mhat=float(m)+eps
                dl=max(abs(mhat)-eps,0.)
                vu=float(v)+.2
                bound=(math.sqrt(dl*dl+vu)-dl)/2
                assert float(evsi) <= bound+1e-14
                robust += 1
    after = {p: sha(p) for p in before}
    assert after == before
    assert sha(D/'MATHHARNESS103_FROZEN.json') == source['strength_weights_sha256']
    result=dict(status='completed',exit_code=0,python=platform.python_version(),
                assertion_tested='Reproduce independent audit outputs; finite moment checks; immutable source hashes',
                commands=commands,input_files_unchanged=len(before),strength_credit=0,
                parent_cost_headroom=dict(calls=calls,games=120,lambda_calls=.01,max_delta_U_same_trajectories=headroom),
                exact_bootstrap=dict(bb95=bb,ordinary_zero_mass=.95**20,ordinary95=[0.,.05],one_sided_signflip=.5),
                finite_moment_bound_cases=cases,robust_moment_cases=robust,
                non_claims=['no new arena','no global convergence bound','no production policy change','no whole-repo CI'])
    (D/'VERIFICATION104.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,sort_keys=True),flush=True)

if __name__ == '__main__':
    main()
