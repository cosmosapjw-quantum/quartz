"""Replay the exploratory joint-target study. Do not pool it with the main test."""
from collections import Counter
from pathlib import Path
import sys
import json

from analyze import (GAMES, SEEDS, SCHEDULE, OPPONENTS, NS, check, compare, load,
                     validate_tick, measure, MODES)
from shadow import f32, validate, estimate, recover, first


def labels(v, full):
    before = [f32(a['w']) for a in v]
    after = [min(w, f32(a['proposed'])) if a['total'] > 4 else w
             for w, a in zip(before, v)]
    winner = first(before)
    for i, c, z, original in validate(v, full):
        gain = 0.
        if i == winner:
            rival = max(val for k, val in enumerate(after) if k != i)
            gain = max(0., rival-after[i])
        assert 0 <= gain <= original+2.e-7
        yield i, c, z, original, gain


def verify(main, base, guard, new):
    assert __debug__
    out = dict(games=0, passes=0, moves=0, cells={})
    assert json.loads((new/'env.json').read_text())['binary'] == json.loads(
        (guard/'env.json').read_text())['binary']
    for g, n in GAMES.items():
        train_fits = [f for f in load(main, 'fits') if f['game'] == g]
        assert len(train_fits) == 8
        train = dict(cpu=sum(f['cpu'] for f in train_fits),
                     wall=sum(f['clock'] for f in train_fits))
        charge, delta, diag = Counter(), Counter(), Counter()
        prior_games, fresh = set(), set()
        blocks = []
        whole = {a: [] for a in MODES}
        for s in SEEDS:
            tag = f'{g}-{s}'
            original = json.loads((base/(tag+'-fit.json')).read_text())
            added = json.loads((new/(tag+'-cost.json')).read_text())
            for k in ['cpu', 'wall']:
                assert added[k] > 0
                delta[k] += added[k]/NS
                charge[k] += (original[k]+added[k])/NS
            trained = [list() for _ in range(13)]
            reference = recover(original)
            seen = set()
            for h, actions in original['examples']:
                seen.add(tuple(h))
                for i, c, z, old, gain in labels(actions, False):
                    for j in (0, 1+c, 5+2*c+z):
                        trained[j].append(gain)
            gate = json.loads((new/(tag+'-gate.json')).read_text())
            for vec, desc in zip(trained, [gate['all'], *gate['coarse'], *gate['fine']]):
                assert desc['n'] == len(vec)
                assert desc['flips'] == sum(x > 0 for x in vec)
                assert abs(desc['sum'] - sum(vec)) < 1.e-10
            diag['train_flips'] += gate['all']['flips']
            seen.update(tuple(r['moves']) for r in load(base, tag+'-reference'))
            refs = load(new, tag+'-reference')
            assert len(refs) == 128
            for r in refs:
                assert tuple(r['moves']) not in seen
                v = r['v']
                current = first([f32(a['w']) for a in v])
                all_values = [min(map(f32, a['values']), default=f32(a['w'])) for a in v]
                diag['replies'] += sum(a['total'] for a in v)
                diag['positions'] += 1
                lookup = {a['key']: val for a, val in zip(v, all_values)}
                fixed = {p[0]: lookup[p[1]] for p in r['fixed']}
                assert set(fixed) == set(MODES)
                diag['improved'] += fixed['Risk'] > fixed['Direct']
                diag['worse'] += fixed['Risk'] < fixed['Direct']
                diag['full_flips'] += max(all_values) > all_values[current]
                for i, c, z, old, gain in labels(v, True):
                    diag['eligible'] += 1
                    truths = dict(isolated=old > 0, joint=gain > 0,
                                  useful=old > 0 and max(all_values) > all_values[current],
                                  full=i == current and max(all_values) > all_values[current])
                    diag.update({k:int(x) for k,x in truths.items()})
                    for bins, name in [(reference, 'original'), (trained, 'joint')]:
                        p, coarse, fine, screen, admit, value = estimate(bins, c, z)
                        score = fine if screen else coarse
                        diag[name+'_accepted'] += admit
                        for k, y in truths.items():
                            diag[name+'_'+k+'_caught'] += admit and y
                            diag[name+'_'+k+'_brier'] += (y-score)**2
                            diag[name+'_'+k+'_global_brier'] += (y-p)**2
            prior_games.update(tuple(r['opening']) for r in load(base, tag+'-7000'))
            prior_games.update(tuple(r['opening']) for r in load(guard, tag))
            games = load(new, tag+'-7000')
            assert len(games) == 36
            blocks.append(games)
            for i in range(6):
                batch = [r for r in games if r['index'] == i]
                assert len(batch) == 6 and {(r['plus'],r['minus']) for r in batch} == SCHEDULE
                assert len({(tuple(r['opening']), r['trace'][0]['signature']) for r in batch}) == 1
                for r in batch:
                    assert (r['n'], r['width'], r['fixed'], r['time'], r['seed']) == (
                        n, 4, 0, 7000000, 9101000+1000*(s-291201))
                    fresh.add(tuple(r['opening']))
                    out['passes'] += check(r)
                    out['games'] += 1
                    out['moves'] += len(r['trace'])
                    for t in r['trace']:
                        arm = r['plus' if t['player'] == 1 else 'minus']
                        validate_tick(t, arm)
                        whole[arm].append(t)
        for k in diag:
            if k.endswith('_brier'):
                diag[k] /= diag['eligible']
        assert len(fresh) == 48 and fresh.isdisjoint(prior_games)
        comps = {}
        for arm in OPPONENTS:
            entry = compare(blocks, arm, train, charge, arm == 'Direct')
            entry['primary'] = False
            comps['Risk_'+arm] = entry
        out['cells'][g+'_7000'] = dict(calibration=charge, extra=delta, diagnostic=diag,
            modes={a:measure(v) for a, v in whole.items()}, comparisons=comps)
    assert out['games'] == 576
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    print(json.dumps(verify(*map(Path, sys.argv[1:])), indent=1, allow_nan=False))
