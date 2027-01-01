from fractions import Fraction as F
from pathlib import Path
import hashlib, json

K, r, u, a, L, d = F(1, 5), F(1, 100), F(1, 20), F(1, 50), F(7, 10), F(1, 5)
lo = K // (u - r) + 1
hi = 1 + d // (L * a)
assert (lo, hi) == (6, 15)
assert K + 10 * r == F(3, 10) and 10 * u == F(1, 2)
assert (L * 9 * a) ** 2 == F(3969, 250000)
rows = []
for tau in range(1, 31):
    policy = lo <= tau <= hi
    checked = K + tau * r < tau * u and (L * (tau - 1) * a) ** 2 <= d * d
    assert policy == checked
    rows.append({"tau": tau, "certified_epoch": policy})
# Actual variance can be zero even when a loose positive envelope rejects.
assert F(0) <= d * d and (L * 29 * a) ** 2 > d * d
result = {
    "schema": "origin158_theory_R01_check/v1",
    "status": "passed",
    "arithmetic": "exact fractions.Fraction",
    "integer_cases": len(rows),
    "window": [int(lo), int(hi)],
    "rows": rows,
    "scope": "equivalence of the stated envelope rule and integer window, not actual-variance necessity",
    "scope_counterexample": "actual V=0 with a loose upper envelope can remain feasible at tau=30",
    "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
Path(__file__).with_name("R01_CHECK.json").write_text(
    json.dumps(result, indent=2, sort_keys=True) + "\n"
)
print(
    json.dumps(
        {k: result[k] for k in ("status", "integer_cases", "window", "source_sha256")}
    )
)
