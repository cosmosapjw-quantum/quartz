"""Exact nonnegative product-memory witness for the generic bounded domain."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path


def ema(values, rate):
    value = Q(0)
    for item in values:
        value = rate * value + (1 - rate) * item
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    x = [Q(4, 5), Q(-1), Q(3, 10)]
    X = [Q(1, 2) + item / 4 for item in x]
    Yp = list(X)
    Ym = [Q(1, 2) - item / 4 for item in x]
    marginal = {}
    for rate in (Q(1, 2), Q(3, 4)):
        values = [ema(z, rate) for z in (X, Yp, Ym)]
        assert values[0] == values[1] == values[2]
        marginal[str(rate)] = str(values[0])
    qp = ema([a * b for a, b in zip(X, Yp)], Q(1, 2))
    qm = ema([a * b for a, b in zip(X, Ym)], Q(1, 2))
    assert qp == Q(31, 128) and qm == Q(25, 128)
    raw = [[a / (1 - a) for a in row] for row in (X, Yp, Ym)]
    for actual, transformed in zip(raw, (X, Yp, Ym)):
        assert all(0 <= a <= 16 for a in actual)
        assert [a / (1 + abs(a)) for a in actual] == transformed
    bound = Q(256, 289)
    for rate in (Q(1, 2), Q(9, 10)):
        state = Q(0)
        for k in range(100):
            state = rate * state + (1 - rate) * bound
            assert state == bound * (1 - rate ** (k + 1))
            assert 0 <= state <= bound
    result = {
        "schema": "origin156_nonnegative_trace_witness/v1",
        "status": "exact_finite_assertions_verified",
        "transformed_channels": [[str(a) for a in row] for row in (X, Yp, Ym)],
        "finite_raw_softsign_preimages": [[str(a) for a in row] for row in raw],
        "marginal_emas": marginal,
        "product_states": [str(qp), str(qm)],
        "generic_raw_domain": "[0,16], no boolean/count constraints imposed",
        "native_header_realization": "not established; root-key boolean and count-ratio constraints require separate witnesses",
        "uniform_native_clip_product_bound": str(bound),
        "constant_input_bound_steps_checked_per_decay": 100,
        "not_claimed": [
            "native trajectory realization",
            "learned routing benefit",
            "floating point interval enclosure",
        ],
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
