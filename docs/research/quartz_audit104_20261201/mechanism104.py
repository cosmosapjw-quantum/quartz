#!/usr/bin/env python3
"""Read-only Origin103 mechanism audit. Historical sensitivity, no new trial.

Remote reproduction:
OPENBLAS_NUM_THREADS=1 python3 mechanism104.py --docs <Origin103 docs>
Local exact examples:
python3 mechanism104.py --examples-only
"""
import argparse
import collections
from fractions import Fraction
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform


def examples():
    states = [(u, v, 1 if u != v else -1) for u, v in itertools.product((0, 1), repeat=2)]
    def evsi(ids):
        groups = collections.defaultdict(list)
        for s in states:
            groups[tuple(s[i] for i in ids)].append(s[2])
        return sum(Fraction(len(g), 4) * max(Fraction(sum(g), len(g)), 0) for g in groups.values())
    single = [evsi([i]) for i in (0, 1)]
    joint = evsi([0, 1])
    assert single == [0, 0] and joint == Fraction(1, 2)
    price = Fraction(1, 10)
    assert joint - 2 * price == Fraction(3, 10)
    # A channel having arbitrarily small variance can still reveal D exactly.
    tiny = Fraction(1, 10**12)
    obs = [(tiny * d, d) for d in (-1, 1)]
    assert len({o for o, d in obs}) == 2
    return {
        "assertion_tested": "Finite exact counterexamples to inference from single-query or low raw-amplitude saturation to all-policy saturation",
        "arithmetic": "fractions.Fraction",
        "xor_states": states,
        "xor_single_query_evsi": [str(x) for x in single],
        "xor_joint_evsi": str(joint),
        "xor_joint_net_at_01_per_query": str(joint - 2 * price),
        "small_amplitude_signal": str(tiny),
        "small_amplitude_raw_variance": str(tiny * tiny),
        "small_amplitude_exact_evsi": "1/2",
        "scope": "Constructed finite metalevel problems, not observed Quartz game mechanisms",
    }


def analyze(docs):
    import numpy as np
    lock = json.loads((docs / 'CAL_LOCK103.json').read_text())
    source_files = [docs / n for n in ('CAL_LOCK103.json', 'MODEL103.json', 'FIT103.json', 'anchor103.py')]
    rows = []
    observed_hashes = {}
    for f in lock['files']:
        fp = Path(f['file'])
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == f['sha256']
        observed_hashes[str(fp)] = digest
        source_files.append(fp)
        for q in map(json.loads, gzip.open(fp, 'rt')):
            if 'continuations' not in q:
                continue
            j, s = q['job'], q['receipt']['initial103']
            b, r = s['pair']
            pp = {e[0]: e[3] for e in s['edges']}
            gg = {a: np.array(v[:6]) for a, v in s['geometry']}
            h = j['history']
            x = np.r_[1, len(h)/49, len(h)%2, int(j['seed']==41), int(j['seed']==211),
                      math.log(max(pp[r], 1e-12)/max(pp[b], 1e-12)), (gg[r]-gg[b])/4]
            u = [g['actor']*g['winner']-.01*g['own_calls'] for g in q['continuations']]
            v = [v['root_return'] for v in q['receipt']['observed103']['visits']]
            z = np.array([u[1]-u[0], (v[0]+v[1])/math.sqrt(2), (v[1]-v[0])/math.sqrt(2)])
            rows.append((j['family'], x, z, j['seed']))
    hashes_before = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    fam = np.array([r[0] for r in rows])
    X, Z = np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])
    cnt = collections.Counter(fam)
    w = np.array([1/cnt[f] for f in fam])
    families = sorted(cnt)

    def fit(xx, zz, ww, scale):
        P = np.linalg.inv(2*np.eye(xx.shape[1]) + xx.T@(ww[:, None]*xx))
        M = P@xx.T@(ww[:, None]*zz)
        E = zz-xx@M
        residual = E.T@(ww[:, None]*E)
        ridge = 2*M.T@M
        prior = np.diag([1, .01*scale, .01*scale])
        S = (prior+residual+ridge)/(2+ww.sum())
        return M, P, S, residual, ridge, prior

    def gain(m, s):
        if s == 0:
            return max(m, 0.)
        z = m/s
        return max(0., s*math.exp(-z*z/2)/math.sqrt(2*math.pi) + .5*m*math.erfc(-z/math.sqrt(2)))

    M, P, S, E, R, Q = fit(X, Z, w, 1)
    recorded = json.loads((docs/'MODEL103.json').read_text())
    fit_error = max(float(np.max(abs(a-np.array(recorded[k])))) for k, a in [('M', M), ('P', P), ('S', S)])
    assert fit_error < 1e-12
    mu = np.average(Z, axis=0, weights=w)
    cov = (Z-mu).T@(w[:, None]*(Z-mu))/w.sum()
    result = {
        'assertion_tested': 'Reconstruct 260 parent-continuation pairs and evaluate same three family folds at four covariance-prior scales; no model deployment',
        'scope': 'Historical development post-hoc sensitivity only; zero prospective strength credit',
        'pairs': len(rows), 'families': len(families), 'model_reproduction_max_abs_error': fit_error,
        'raw_mean': mu.tolist(), 'raw_covariance': cov.tolist(),
        'residual_diag': np.diag(E).tolist(), 'ridge_diag': np.diag(R).tolist(),
        'prior_diag': np.diag(Q).tolist(), 'prior_fraction_Sdiag': (np.diag(Q)/np.diag(Q+E+R)).tolist(),
        'oracle_pair_gain_vs_parent': float(np.average(np.maximum(Z[:,0], 0), weights=w)),
        'oracle_gain_after_fixed_02': float(np.average(np.maximum(Z[:,0], 0), weights=w)-.02),
        'zero_feature_columns': np.flatnonzero(np.max(abs(X), axis=0)==0).tolist(),
        'range_D': [float(Z[:,0].min()), float(Z[:,0].max())], 'sensitivity': {},
    }
    for scale in [1, .1, .01, 0]:
        out = []
        for i in range(3):
            hold = np.isin(fam, families[i::3])
            MM, PP, SS, *_ = fit(X[~hold], Z[~hold], w[~hold], scale)
            for mode, ids in [('DIFF', [2]), ('FULL', [1,2])]:
                c = SS[ids, 0]
                ww = np.linalg.solve(SS[np.ix_(ids, ids)], c)
                vv = float(c@ww)
                for j in np.flatnonzero(hold):
                    m = X[j]@MM
                    t = 1+X[j]@PP@X[j]
                    prior = m[0]
                    post = prior+ww@(Z[j,ids]-m[ids])
                    sd = math.sqrt(max(t*vv, 0))
                    g = gain(prior, sd)
                    evsi = g-max(prior, 0)
                    buy = evsi>.02
                    d = Z[j,0]
                    out.append((mode, w[j], (d-prior)**2, (d-post)**2, d*(post>0)-.02,
                                (d*(post>0)-.02)*buy+d*(prior>0)*(not buy), buy, evsi,
                                post-prior, d*(prior>0)))
        result['sensitivity'][str(scale)] = {}
        for mode in ['DIFF', 'FULL']:
            aa = np.array([r[1:] for r in out if r[0]==mode])
            names = ['mse_prior','mse_post','fixed_net','threeway_net','threeway_buy','mean_evsi','mean_posterior_delta','prior_net']
            result['sensitivity'][str(scale)][mode] = dict(zip(names, np.average(aa[:,1:], axis=0, weights=aa[:,0]).tolist()))
    hashes_after = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in source_files}
    assert hashes_before == hashes_after
    result['input_sha256'] = hashes_after
    result['inputs_unchanged'] = True
    result['software'] = {'python': platform.python_version(), 'numpy': np.__version__}
    result['checks'] = {'raw_hashes_match_lock': True, 'model_reproduces_below_1e-12': True, 'families_disjoint_per_fold': True}
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples-only', action='store_true')
    ap.add_argument('--docs', type=Path)
    args = ap.parse_args()
    payload = {'finite_examples': examples()}
    if not args.examples_only:
        assert args.docs is not None, '--docs required'
        payload['historical_sensitivity'] = analyze(args.docs)
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
