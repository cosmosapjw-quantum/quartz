from itertools import product
from fractions import Fraction as F
from functools import lru_cache
import json, math

I = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]


def D(a, i):
    return max([0] + [u - a[i][0] for j, (l, u) in enumerate(a) if j != i])


def R(a):
    return min(D(a, i) for i in range(len(a)))


def tight(a, i, v):
    return a[:i] + ((v, v),) + a[i + 1 :]


n = cases = nonmyopic = 0
witness = None
for k in range(1, 5):
    for a in product(I, repeat=k):
        r = R(a)
        assert r == min(
            max(max(v) - v[i] for v in product(*(range(l, u + 1) for l, u in a)))
            for i in range(k)
        )
        n += 1
        gains = []
        for i, (l, u) in enumerate(a):
            for v in range(l, u + 1):
                t = tight(a, i, v)
                assert 0 <= R(t) <= r
                cases += 1
                gains.append(r - R(t))
        # nonmyopic only for endpoint LOSS actions: two disproofs can close a decision
        if r and k >= 3:
            for i, j in product(range(k), repeat=2):
                if i == j or a[i][0] != -1 or a[j][0] != -1:
                    continue
                if (
                    R(tight(a, i, -1)) == R(tight(a, j, -1)) == r
                    and R(tight(tight(a, i, -1), j, -1)) < r
                ):
                    nonmyopic += 1
                    if witness is None:
                        witness = dict(
                            intervals=a,
                            i=i,
                            j=j,
                            before=r,
                            after=R(tight(tight(a, i, -1), j, -1)),
                        )
                    break
# Information about an independent hidden nuisance may exceed relevant information,
# but not reduce the robust decision width. Gibbs variational identity tested.
rho = (0.2, 0.3, 0.5)
g = (0.0, 0.4, 0.8)
T = 0.7
Z = sum(p * math.exp(v / T) for p, v in zip(rho, g))
pi = [p * math.exp(v / T) / Z for p, v in zip(rho, g)]
for q in [(1.0, 0.0, 0.0), (0.2, 0.3, 0.5), tuple(pi)]:
    kl = lambda x, y: sum(p * math.log(p / r) for p, r in zip(x, y) if p)
    val = sum(p * v for p, v in zip(q, g)) - T * kl(q, rho)
    assert abs(T * math.log(Z) - val - T * kl(q, pi)) < 1e-12
print(
    json.dumps(
        dict(
            interval_profiles=n,
            exact_refinements=cases,
            complementary_disproof_profiles=nonmyopic,
            witness=witness,
            gibbs_pi=pi,
        )
    )
)
