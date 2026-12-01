#!/usr/bin/env python3
"""Read-only Origin103 statistical audit. No fit, evaluator or repo mutation.

Run on the authorized host with Python's standard library. Stdout is JSON.
The paired sign-flip is a sensitivity diagnostic requiring family exchangeability
under the null, not evidence that the fixed benchmark was randomly sampled.
"""
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path

REPO = Path('/home/cosmosapjw/quantum/research/quartz_multigame_decomp_20261130')
RUN = Path('/home/cosmosapjw/quantum/research/quartz_origin103_anchor_run_20261201')
DOC = REPO / 'docs/research/quartz_origin103_anchor_20261201'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    lock_path = DOC / 'NN_LOCK103.json'
    lock = json.loads(lock_path.read_text())
    provenance = {str(lock_path): sha(lock_path)}
    games = []
    all_games = []
    for binding in lock['files']:
        path = Path(binding['file'])
        assert sha(path) == binding['sha256']
        provenance[str(path)] = sha(path)
        with gzip.open(path, 'rt') as handle:
            for line in handle:
                game = json.loads(line)
                all_games.append(game)
                if not game['job']['primary'] or game['arm'] == 'B32':
                    continue
                own = [row for row in game['rows'] if row['arm'] == game['arm']]
                game['Y'] = game['winner'] * game['color']
                game['calls'] = sum(row['calls'] for row in own)
                game['U'] = game['Y'] - .01 * game['calls']
                games.append(game)
    assert len(all_games) == lock['counts']['games'] == 936
    assert sum(sum(row['calls'] for row in g['rows']) for g in all_games) == lock['counts']['calls'] == 28367
    key = lambda g: (g['seed'], g['color'], g['job']['family'], g['arm'])
    indexed = {key(game): game for game in games}
    assert len(indexed) == len(games) == 720
    families = sorted({g['job']['family'] for g in games})
    assert len(families) == 20
    out = {'schema': 'audit104_independent_statistics_v1',
           'evidence_status': 'read-only reanalysis of previously credited Origin103 data; zero new strength credit',
           'source_sha256': provenance, 'primary_candidate_games': len(games),
           'family_clusters': len(families), 'contrasts': {}}
    contrasts = [('ANCH_PRIOR', 'PAID_PRIOR'), ('KG_FULL', 'PAID_PRIOR'),
                 ('KG_FULL', 'ANCH_PRIOR'), ('FIXED_FULL', 'ANCH_PRIOR'),
                 ('FIXED_DIFF', 'ANCH_PRIOR'), ('FIXED_FULL', 'FIXED_DIFF')]
    for a, b in contrasts:
        rows, grouped = [], []
        for family in families:
            within = []
            for seed in [41, 101, 211]:
                for color in [-1, 1]:
                    x, y = indexed[(seed, color, family, a)], indexed[(seed, color, family, b)]
                    d = {'family': family, 'seed': seed, 'color': color,
                         'delta_Y': x['Y'] - y['Y'],
                         'delta_calls': x['calls'] - y['calls'],
                         'delta_U': x['U'] - y['U'],
                         'same_history': x['history'] == y['history']}
                    within.append(d)
                    rows.append(d)
            grouped.append({'family': family, **{
                k: statistics.mean(d[k] for d in within)
                for k in ['delta_Y', 'delta_calls', 'delta_U']}})
        values = [d['delta_U'] for d in grouped]
        loo = [statistics.mean(values[:i] + values[i+1:]) for i in range(len(values))]
        nonzero = [v for v in values if abs(v) > 1e-12]
        out['contrasts'][a + '-' + b] = {
            'mean_delta_U': statistics.mean(values),
            'mean_delta_Y': statistics.mean(d['delta_Y'] for d in grouped),
            'mean_delta_score': statistics.mean(d['delta_Y'] for d in grouped) / 2,
            'mean_delta_calls': statistics.mean(d['delta_calls'] for d in grouped),
            'positive_U_families': sum(v > 1e-12 for v in nonzero),
            'negative_U_families': sum(v < -1e-12 for v in nonzero),
            'nonzero_Y_families': sum(abs(d['delta_Y']) > 1e-12 for d in grouped),
            'leave_one_family_out_delta_U_range': [min(loo), max(loo)],
            'same_history_pairs': sum(d['same_history'] for d in rows),
            'game_pairs': len(rows),
            'changed_payoff_games': [d for d in rows if d['delta_Y']],
            'per_family': grouped}
    # Exact ordinary family bootstrap for the empirical vector [1/3, 0, ..., 0].
    cdf, quantiles = 0., {}
    for k in range(21):
        cdf += math.comb(20, k) * .05**k * .95**(20-k)
        for q in [.025, .975]:
            if str(q) not in quantiles and cdf >= q:
                quantiles[str(q)] = k / 60
    out['single_positive_family_diagnostic'] = {
        'ordinary_bootstrap_probability_zero': .95**20,
        'ordinary_bootstrap_percentile95_delta_U': quantiles,
        'paired_signflip_one_sided_p': .5,
        'paired_signflip_two_sided_p': 1.,
        'nonzero_families': 1,
        'bb_positive_mean_almost_sure_reason': 'Dirichlet weights are strictly positive on one observed positive and nineteen zero family effects.',
        'interpretation': 'Both bootstraps condition on observed support. Neither establishes absence of losses on unseen families.'}
    parent = [g for g in games if g['arm'] == 'PAID_PRIOR']
    out['exposure'] = {
        'parent_zero_call_games': sum(g['calls'] == 0 for g in parent),
        'parent_game_count': len(parent),
        'all_zero_call_families': [f for f in families if all(g['calls'] == 0 for g in parent if g['job']['family'] == f)],
        'strata': {}}
    for stratum in ['early', 'mid']:
        rows = [g for g in parent if g['job']['stratum'] == stratum]
        out['exposure']['strata'][stratum] = {
            'games': len(rows), 'wins': sum(g['Y'] == 1 for g in rows),
            'losses': sum(g['Y'] == -1 for g in rows),
            'zero_call_games': sum(g['calls'] == 0 for g in rows),
            'physical_own_calls': sum(g['calls'] for g in rows)}
    out['historical_comparability'] = []
    for n, directory in [(100, 'quartz_origin100_divergent_20261201'),
                         (101, 'quartz_origin101_native_20261201'),
                         (102, 'quartz_origin102_information_20261201'),
                         (103, 'quartz_origin103_anchor_20261201')]:
        path = REPO / 'docs/research' / directory / (f'PLAN{n}.json' if n < 102 else f'NN_PLAN{n}.json')
        plan = json.loads(path.read_text())
        nn = [r for r in plan['nn'] if r.get('primary', True)]
        out['historical_comparability'].append({
            'cycle': n, 'plan_sha256': sha(path), 'nn_families': len(nn),
            'arms': plan['nn_arms'], 'price': plan['price_nn'],
            'strata': {str(s): sum(r.get('stratum') == s for r in nn) for s in {r.get('stratum') for r in nn}},
            'model_sha256': {seed: info['sha256'] for seed, info in plan['models'].items()}})
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
