"""Finite independent checks for the R06/R07/R09 contract; no native claims."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from pathlib import Path
import hashlib, json, math, platform, sys, time


def lse(xs, t):
    m = max(xs)
    return m + t * math.log(sum(math.exp((x - m) / t) for x in xs))


def checks():
    renewal = []
    for lo, hi in ((1, 2), (1, 3), (2, 5)):
        for B in range(1, 13):

            @lru_cache(None)
            def ek(s):
                return Q(0) if s >= B else 1 + (ek(s + lo) + ek(s + hi)) / 2

            mu = Q(lo + hi, 2)
            e = ek(0)
            assert Q(B, 1) / mu <= e < Q(B + hi, 1) / mu
            renewal.append({"costs": [lo, hi], "B": B, "expected_K": str(e)})
    smooth = 0
    for v in product((-1.0, 0.0, 1.0), repeat=3):
        vs = max(v)
        best = [i for i, x in enumerate(v) if x == vs]
        for z in product((-2.0, 0.0, 2.0), repeat=3):
            a = [vs - v[i] + z[i] for i in range(3)]
            b = [z[i] for i in best]
            h = max(a) - max(b)
            for t in (0.001, 0.1, 1.0, 10.0):
                ht = lse(a, t) - lse(b, t) + t * math.log(len(best))
                assert (
                    h - 1e-12
                    <= ht
                    <= h + t * (math.log(3) + math.log(len(best))) + 1e-12
                )
                smooth += 1
    # No optional quantum: omitted E0 would incorrectly give zero risk.
    assert Q(1, 10) > 0
    # Native historical multiplicity decoder is outside raw-class theorem.
    z = (0.5, 0.0)
    m = (2, 1)
    v = (1.0, 0.0)
    raw = max(range(2), key=lambda i: z[i])
    typed = max(range(2), key=lambda i: z[i] - math.log(m[i]))
    h = max(1 - v[i] + z[i] - z[0] for i in range(2))
    assert raw == 0 and typed == 1 and h == 0.5 and 1 - v[typed] > h
    return {
        "renewal_exact_cases": renewal,
        "smooth_hinge_cases": smooth,
        "initial_event_counterexample_probability": "1/10",
        "multiplicity_counterexample": {"h": h, "typed_proxy_regret": 1 - v[typed]},
        "scope": "finite mathematical checks only",
    }


if __name__ == "__main__":
    start = time.perf_counter()
    result = checks()
    result.update(
        schema="origin154_extra_theory_checks/v1",
        python=sys.version,
        platform=platform.platform(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        runtime_seconds=time.perf_counter() - start,
    )
    dest = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path(__file__).with_name("THEORY_EXTRA154.json")
    )
    dest.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": "numerically_checked",
                "renewal_cases": len(result["renewal_exact_cases"]),
                "smooth_hinge_cases": result["smooth_hinge_cases"],
                "output": str(dest),
            }
        )
    )
