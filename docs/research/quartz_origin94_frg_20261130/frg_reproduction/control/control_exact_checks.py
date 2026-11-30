#!/usr/bin/env python3
"""Exact finite witnesses for CONTROL_QUOTIENT_THEORY.md; no Quartz execution."""
from __future__ import annotations
import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import platform
import sympy as sp


def serial(x):
    if isinstance(x, F):
        return str(x)
    if isinstance(x, sp.Basic):
        return str(x)
    if isinstance(x, dict):
        return {str(k): serial(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [serial(v) for v in x]
    return x


records = []


def record(name, condition, **detail):
    ok = bool(condition)
    records.append(dict(name=name, passed=ok, detail=serial(detail)))
    if not ok:
        raise AssertionError(name)


def expectation(row, values):
    return sum((p * v for p, v in zip(row, values)), F(0))


def dynamic(stop, cost, transition, horizon):
    values = [list(stop)]
    decisions = [[0] * len(stop)]
    qvalues = []
    for _ in range(horizon):
        choices = [[stop[x], -cost[x] + expectation(transition[x], values[-1])]
                   for x in range(len(stop))]
        decisions.append([int(v[1] > v[0]) for v in choices])
        values.append([max(v) for v in choices])
        qvalues.append(choices)
    return values, decisions, qvalues


def evaluate_fixed_policy(stop, cost, transition, policy, horizon):
    # Recursive policy-tree evaluation, separate from maximizing DP.
    def go(x, h):
        if h == 0 or policy[(h, x)] == 0:
            return stop[x]
        return -cost[x] + sum((p * go(xp, h - 1)
                              for xp, p in enumerate(transition[x])), F(0))
    return [go(x, horizon) for x in range(len(stop))]


def run():
    fine_stop = [F(1, 5), F(1, 5), F(4, 5), F(4, 5)]
    fine_cost = [F(1, 10)] * 4
    fine_p = [[F(1, 4), 0, F(3, 4), 0],
              [0, F(1, 4), 0, F(3, 4)],
              [0, F(1, 4), 0, F(3, 4)],
              [F(1, 4), 0, F(3, 4), 0]]
    q = [0, 0, 1, 1]
    coarse_stop = [F(1, 5), F(4, 5)]
    coarse_cost = [F(1, 10)] * 2
    coarse_p = [[F(1, 4), F(3, 4)]] * 2
    pushed = [[sum((row[i] for i in range(4) if q[i] == j), F(0))
               for j in range(2)] for row in fine_p]
    record('row_stochasticity', all(sum(r) == 1 and min(r) >= 0 for r in fine_p + coarse_p))
    record('controlled_pushforward_identity', all(pushed[x] == coarse_p[q[x]] for x in range(4)),
           pushed_rows=pushed)
    record('hidden_transition_difference_retained', fine_p[0] != fine_p[1])
    fv, fp, _ = dynamic(fine_stop, fine_cost, fine_p, 4)
    cv, cp, _ = dynamic(coarse_stop, coarse_cost, coarse_p, 4)
    record('exact_quotient_values_h0_to_h4',
           all(fv[h][x] == cv[h][q[x]] for h in range(5) for x in range(4)),
           fine=fv, coarse=cv)
    record('exact_quotient_action_lift_h0_to_h4',
           all(fp[h][x] == cp[h][q[x]] for h in range(5) for x in range(4)))
    record('hand_values_A_h0_to_h3', [cv[h][0] for h in range(4)] ==
           [F(1, 5), F(11, 20), F(51, 80), F(211, 320)])

    enumerated_counts = []
    for h in range(4):
        keys = [(k, x) for k in range(1, h + 1) for x in range(2)]
        brute = [None] * 2
        count = 0
        for bits in product([0, 1], repeat=len(keys)):
            got = evaluate_fixed_policy(coarse_stop, coarse_cost, coarse_p,
                                        dict(zip(keys, bits)), h)
            brute = [v if old is None else max(v, old) for v, old in zip(got, brute)]
            count += 1
        record(f'exhaustive_markov_policy_value_h{h}', brute == cv[h],
               evaluated_policies=count, brute=brute)
        enumerated_counts.append(count)

    # A declared approximate projection: asymmetry within A fibers.
    astop = [F(1, 5), F(21, 100), F(4, 5), F(4, 5)]
    acost = [F(1, 10), F(3, 25), F(1, 10), F(1, 10)]
    ap = [[F(1, 5), 0, F(4, 5), 0], [0, F(3, 10), 0, F(7, 10)],
          [0, F(1, 4), 0, F(3, 4)], [F(1, 4), 0, F(3, 4), 0]]
    bstop = [F(41, 200), F(4, 5)]
    bcost = [F(11, 100), F(1, 10)]
    bp = coarse_p
    av, _, _ = dynamic(astop, acost, ap, 4)
    bv, bpi, _ = dynamic(bstop, bcost, bp, 4)
    reward_error = max(abs(astop[x] - bstop[q[x]]) for x in range(4))
    enclosures = [reward_error]
    defects, tv_enclosures, policy_values, losses = [], [], [], []
    for h in range(1, 5):
        lift = [bv[h - 1][q[x]] for x in range(4)]
        residuals = [(-acost[x] + expectation(ap[x], lift)) -
                     (-bcost[q[x]] + expectation(bp[q[x]], bv[h - 1])) for x in range(4)]
        eta = max(abs(x) for x in residuals)
        defects.append(eta)
        enclosures.append(max(reward_error, eta + enclosures[-1]))
        osc = max(bv[h - 1]) - min(bv[h - 1])
        tvbound = F(1, 100) + F(1, 20) * osc
        tv_enclosures.append(tvbound)
        lifted_policy = {(k, x): bpi[k][q[x]] for k in range(1, h + 1) for x in range(4)}
        pv = evaluate_fixed_policy(astop, acost, ap, lifted_policy, h)
        policy_values.append(pv)
        losses.append([av[h][x] - pv[x] for x in range(4)])
    record('approximate_reward_error', reward_error == F(1, 200), value=reward_error)
    record('backward_defect_TV_bound_h1_to_h4', all(a <= b for a, b in zip(defects, tv_enclosures)),
           direct_defects=defects, TV_enclosures=tv_enclosures)
    record('approximate_value_transfer_h0_to_h4',
           all(abs(av[h][x] - bv[h][q[x]]) <= enclosures[h] for h in range(5) for x in range(4)),
           E=enclosures, fine=av, coarse=bv)
    record('lifted_policy_regret_h1_to_h4',
           all(0 <= losses[h - 1][x] <= 2 * enclosures[h]
               for h in range(1, 5) for x in range(4)), losses=losses)

    hit_value = max(F(1, 2), F(3, 4))
    miss_value = max(F(1, 2), F(3, 4) - F(3, 10))
    record('cache_cost_changes_buy_stop',
           hit_value == F(3, 4) and miss_value == F(1, 2)
           and F(3, 4) > F(1, 2) > F(3, 4) - F(3, 10),
           hit=hit_value, miss=miss_value)
    informative = max(F(1, 2), F(3, 4) - F(1, 10))
    uninformative = max(F(1, 2), F(1, 2) - F(1, 10))
    record('future_information_changes_buy_stop', informative == F(13, 20) and uninformative == F(1, 2),
           informative=informative, uninformative=uninformative)
    record('retention_enabledness_must_be_preserved',
           max([F(1, 2)]) == F(1, 2) and max([F(1, 2), F(4, 5)]) == F(4, 5))

    # Exact symbolic translation of inspected seq_features92, not execution of Rust.
    x = [sp.Rational(i + 1, 100) for i in range(43)]
    x[27] = sp.Rational(1, 4)
    def feature43_to20(previous):
        g = sum(x[37:43]) / 6
        p = x[27]
        return x[:13] + [x[26], p, g, 2 * sp.asin(sp.sqrt(p)) / sp.pi,
                         x[8] * g, x[6] * x[5], sp.Integer(previous is not None and previous != 1)]
    f2, f3 = feature43_to20(2), feature43_to20(3)
    record('source_formula_feature_collision', len(f2) == 20 and f2 == f3,
           scope='formula-level collision; not an observed reachable board pair', feature=f2,
           decoded_retained_actions=[2, 3])
    record('source_formula_fisher_angle', f2[16] == sp.Rational(1, 3), value=f2[16])

    P, Q = [F(1, 2), 0, F(1, 2)], [0, F(1), 0]
    f, g = [F(0), F(1, 2), F(1)], [F(1), F(1, 2), F(0)]
    tv = sum(abs(a - b) for a, b in zip(P, Q)) / 2
    record('TV_one_zero_protected_defect', tv == 1 and expectation(P, f) == expectation(Q, f) == F(1, 2),
           TV=tv, protected_expectations=[expectation(P, f), expectation(Q, f)])
    maximum = [max(a, b) for a, b in zip(f, g)]
    record('linear_observable_preservation_not_max_closure',
           expectation(P, g) == expectation(Q, g) and
           expectation(P, maximum) - expectation(Q, maximum) == F(1, 2),
           max_observable=maximum, max_defect=F(1, 2))

    true = [F(3, 5), F(1, 2)]
    approx = [F(49, 100), F(61, 100)]
    e = max(abs(a - b) for a, b in zip(true, approx))
    chosen = max(range(2), key=lambda i: approx[i])
    loss = max(true) - true[chosen]
    record('nonzero_greedy_loss_within_two_error', loss == F(1, 10) and loss <= 2 * e,
           uniform_option_error=e, loss=loss)
    record('uncertain_margin_does_not_certify_wrong_choice', abs(approx[0] - approx[1]) <= 2 * e)
    true2, approx2 = [F(7, 10), F(2, 5)], [F(17, 25), F(21, 50)]
    e2 = max(abs(a - b) for a, b in zip(true2, approx2))
    record('strict_margin_certifies_correct_choice', approx2[0] - approx2[1] > 2 * e2 and true2[0] > true2[1],
           margin=approx2[0] - approx2[1], twice_error=2 * e2)
    return enumerated_counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    counts = run()
    result = dict(status='exact_finite_assertions_verified',
                  versions=dict(python=platform.python_version(), sympy=sp.__version__),
                  assertions=len(records), passed=sum(r['passed'] for r in records),
                  policy_enumeration_counts=counts,
                  records=records,
                  non_claims=['No actual Quartz engine or game run',
                              'No proof of source feature sufficiency',
                              'Finite cases do not replace the universal proof'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status=result['status'], assertions=result['assertions'], passed=result['passed'])))
