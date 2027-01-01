from itertools import product
import math, json

ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
n = cert = exact = 0
for k in range(1, 5):
    for ii in product(ints, repeat=k):
        for vv in product(*(range(l, u + 1) for l, u in ii)):
            lo = max(l for l, u in ii)
            hi = max(u for l, u in ii)
            v = max(vv)
            assert lo <= v <= hi
            n += 1
            for a, (l, u) in enumerate(ii):
                d = max([0] + [z - l for b, (y, z) in enumerate(ii) if a != b])
                assert v - vv[a] <= d
                if d == 0:
                    assert v == vv[a]
                    cert += 1
            if lo == hi:
                assert any(l == lo and vv[a] == lo for a, (l, u) in enumerate(ii))
                exact += 1
print(json.dumps(dict(profiles=n, certificates=cert, exact=exact)))
