"""Independent interval and recurrence checks (float32 operation order explicit)."""

import math, random, struct, json, itertools, collections as C
from fractions import Fraction as F


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def add(a, b):
    return f32(a + b)


def mul(a, b):
    return f32(a * b)


def div(a, b):
    return f32(a / b)


def q(w, n):
    return div(f32(w), f32(n)) if n else 0.0


def exp(p, c, N, n):
    return div(mul(mul(c, max(0.0, p)), f32(math.sqrt(f32(N)))), add(1.0, f32(n)))


def bounds(w, n, v, k):
    assert n > 0 and k > 0
    y = w
    for _ in range(k - 1):
        y += v
    qs = [q(z, d) for z in (w, y) for d in (n, n + k - 1)]
    return min(qs), max(qs)


def check():
    ct = C.Counter()
    rng = random.Random(129)
    for _ in range(50000):
        n = rng.randrange(1, 2000)
        N = n + rng.randrange(5000)
        k = rng.randrange(1, 17)
        w = sum(f32(rng.uniform(-1, 1)) for _ in range(3)) * n / 3
        v = rng.choice((-1.0, 0.0, 1.0))
        p = f32(rng.random())
        c = f32(rng.uniform(0.001, 4.0))
        m = N - n
        u = f32(rng.random())
        z = f32(rng.uniform(-1, 1)) * m
        ql, qh = bounds(w, n, v, k)
        lo = add(ql, exp(p, c, N, n + k - 1))
        hi = add(qh, exp(p, c, N + k - 1, n))
        upper = add(q(z, m), exp(u, c, N + k - 1, m))
        safe = lo > upper
        for t in range(k):
            a = add(q(w, n + t), exp(p, c, N + t, n + t))
            b = add(q(z, m), exp(u, c, N + t, m))
            assert lo <= a <= hi and b <= upper
            if safe:
                assert a > b
            w += v
            ct["float_interval_points"] += 1
        ct["intervals"] += 1
        ct["strict_safe_intervals"] += safe
    for n, k, q0, v in itertools.product(
        range(1, 10), range(1, 12), [F(-1), F(0), F(1, 3), F(1)], [-1, 0, 1]
    ):
        w = n * q0
        M = F(0)
        for t in range(k):
            a = w / (n + t)
            b = (w + v) / (n + t + 1)
            M += (v - a) * (v - b)
            w += v
        assert M == F(n * k, n + k) * (q0 - v) ** 2
        ct["exact_merge"] += 1
    # Exact negamax and key-suffix updates tested separately in native/reference.
    return dict(
        counts=dict(ct),
        scope="finite f32 interval enclosure with nonnegative finite priors, no FPU; real-rational variance merge not bitwise shortcut",
    )


if __name__ == "__main__":
    print(json.dumps(check(), sort_keys=True))
