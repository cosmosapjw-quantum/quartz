"""QUARTZ v1.3 planning examples. Run python3 reference_math.py (no files needed).
One bounded 7-family score and one (requests, >8ms) count per prelocked block.
The ARENA conditional-null assumptions must hold. This cannot validate real logs.
Toy worlds are equiprobable. Panel signs are independent conditional on test data.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import comb, fsum, log, log1p, prod


def require(ok, why):
    if not ok:
        raise ValueError(why)


def bound(blocks, k=1, M=None):
    """Score L for rational scores, or tail U for integer pairs with fixed cap M.
    Return Fraction rounded toward the conservative side on a 10^-12 grid.
    """
    data = Counter(blocks)
    require(data and type(k) is int and k >= 1, "empty sample or invalid attempt")
    tail = M is not None
    if tail:
        require(type(M) is int and M > 0, "invalid cap")
        for n, d in data:
            require(type(n) is type(d) is int and 0 <= d <= n <= M, "bad counts")
        require(any(n for n, _ in data), "no requests")

        def delta(q, pair):
            return F(19, 20) * (q * pair[0] - pair[1]) / M
    else:
        require(all(type(s) in (int, F) and 0 <= s <= 1 for s in data), "bad score")

        def delta(x, s):
            return F(3, 4) * (s - x) / x

    target, scale = 20 * k * (k + 1), 10**12

    def reaches(i, exact=False):
        # i advances away from the conservative endpoint in either problem.
        x = F(scale - i if tail else i, scale)
        terms = [(delta(x, item), count) for item, count in data.items()]
        if not exact:
            gap = fsum(count * log1p(t) for t, count in terms) - log(target)
            if abs(gap) > 1e-9:
                return gap > 0
        return prod((1 + t) ** count for t, count in terms) >= target

    lo, hi = 0, scale + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if reaches(mid):
            lo = mid
        else:
            hi = mid
    # Exact grid point and neighbor certification, also under python -O.
    require(lo == 0 or reaches(lo, True), "uncertified endpoint")
    require(hi > scale or not reaches(hi, True), "uncertified neighbor")
    return F(scale - lo if tail else lo, scale)


def panel_size(alpha=F(1, 80)):
    """Illustrative per-claim alpha only. Sign component, excludes mean check.
    H0 p<=1/2, design p=4/5, target per-metric power 1-0.2/16.
    """
    require(0 < alpha < 1, "invalid alpha")
    for n in range(1, 501):
        null = alt = 0
        best = None
        for wins in range(n, -1, -1):
            null += comb(n, wins)
            alt += comb(n, wins) * 4**wins
            if F(null, 2**n) > alpha:
                break
            best = (n, wins, F(null, 2**n), F(alt, 5**n))
        if best and best[-1] >= F(79, 80):
            return best
    raise ValueError("panel search exhausted")


def risk(observe, choose):
    """P1 simple regret conditional on observations, then average over histories.
    Bit actions give utility one iff matching the XOR of two independent fair bits.
    """
    groups = defaultdict(list)
    for a, b in product((0, 1), repeat=2):
        groups[observe(a, b)].append((1 - (a ^ b), a ^ b))
    loss = 0
    for worlds in groups.values():
        means = tuple(F(sum(col), len(worlds)) for col in zip(*worlds))
        action = choose(means)
        loss += sum(max(theta) - theta[action] for theta in worlds)
    return F(loss, 4)


def example():
    def bayes(mu):
        return int(mu[1] > mu[0])  # deterministic tie-break

    def both(a, b):
        return a, b

    risks = [
        risk(obs, bayes)
        for obs in (lambda a, b: (), lambda a, b: a, lambda a, b: b, both)
    ]
    require(risks == [F(1, 2)] * 3 + [0], "XOR complementarity")
    require(risk(both, lambda mu: 1 - bayes(mu)) == 1, "actual action matters")
    print(
        "Illustrations only. XOR risks:",
        *risks,
        "joint gain per unit (cost 1 per bit):",
        (risks[0] - risks[3]) / 2,
    )

    # Exact equality L=0.48 by constructing ten factors multiplying to 40.
    def score(factor):
        return F(4, 3) * F(12, 25) * (factor - F(1, 4))

    f = F(3, 2)
    require(bound([score(f)] * 9 + [score(40 / f**9)]) == F(12, 25), "tie")
    # Synthetic U=0.05: 94 factors at 26/25 and an exact rational remainder.
    z = 26**94
    counts = [(16 * z, 0)] * 94 + [(400 * (40 * 25**94 - z), 0)]
    require(bound(counts, M=19 * z) == F(1, 20), "tail equality")
    require(bound([0]) == 0 and bound([(1, 1)], M=1) == 1, "extremes")
    for r, d, expected in [(1200, 1, 0.04916754104), (192, 0, 0.18377686972)]:
        u = bound([(50, d)] * r, M=450)
        require(abs(float(u) - expected) < 1e-10, "tail example")
        print(f"rounds={r} d={d} U={float(u):.12f}")
    for args in [
        ([],),
        ([2],),
        ([1], 0),
        ([(0, 0)], 1, 1),
        ([(2, 1)], 1, 1),
        ([(1, 2)], 1, 1),
        ([(1, -1)], 1, 1),
    ]:
        try:
            bound(*args)
        except ValueError:
            continue
        raise RuntimeError(f"invalid input accepted: {args}")
    n, w, p, power = panel_size()
    require((n, w) == (49, 33), "sign example")
    print(
        f"Sign-only example alpha=1/80 n={n} wins>={w} p={float(p):.6f} power={float(power):.6f}"
    )


if __name__ == "__main__":
    example()
