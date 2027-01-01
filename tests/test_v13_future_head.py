import pytest
import numpy as np
from tools.v13 import future_head as h


def test_cross():
    x = np.array([[0.5, 0.9, 0.1], [-1, 0.6, 0.4]])
    y = np.array([[0.2, 0.2, 0.8], [1, 0.5, 0.5]])
    for m, z in [
        ("OO", x),
        ("CC", y),
        ("CO", np.column_stack((x[:, 0], y[:, 1:]))),
        ("OC", np.column_stack((y[:, 0], x[:, 1:]))),
    ]:
        assert np.array_equal(h.mix(m, x, y), z)
    with pytest.raises(ValueError):
        h.mix("CO", x, y[:1])
    with pytest.raises(ValueError):
        h.mix("ZZ", x, y)


def test_membership():
    assert len(h.schedule()) == len(set(h.schedule())) == 216
    assert len({h.search_seed(k, j) for s, k, j, m in h.schedule()}) == 18
    with pytest.raises(ValueError):
        h.search_seed("hex5", 2)


def test_effects():
    from tools.v13 import future_head_audit as audit

    assert audit.effects(
        {"OO": [0.5, 0.5], "OC": [0.25, 0.25], "CO": [0.75, 0.75], "CC": [0.5, 0.5]}
    ) == {
        "policy": [0.25, 0.25],
        "value": [-0.25, -0.25],
        "interaction": [0, 0],
        "joint": [0, 0],
    }
    ranges = audit.effects({m: [0, 1] for m in h.TREATMENTS})
    assert ranges["policy"] == ranges["value"] == [-1, 1] and ranges["interaction"] == [
        -2,
        2,
    ]
    with pytest.raises(ValueError):
        audit.effects({m: [1, 0] for m in h.TREATMENTS})


def test_incomplete():
    from tools.v13 import future_head_audit as audit

    with pytest.raises(ValueError):
        audit.analyze([])


def test_same_position():
    from tools.v13 import future_head_audit as audit
    from tools.v13.dev_replay import A, B

    controls = {m: [(B, 4, 16), (A, 3 if m[0] == "O" else 1, 48)] for m in h.TREATMENTS}
    assert audit.first_turn(controls) == {"OO": 3, "OC": 3, "CO": 1, "CC": 1}
    controls["OC"][0] = (B, 5, 16)
    with pytest.raises(ValueError):
        audit.first_turn(controls)


def test_equal_move_different_work():
    from tools.v13.future_head_audit import null_cost
    from tools.v13.dev_replay import A, B

    rows = {1: {"OO": [(A, 67, 17)]}, -1: {"OO": [(B, 67, 152)]}}
    assert null_cost(rows) == [(0, 17, 152)]
    rows[1]["OO"][0] = (A, 65, 17)
    with pytest.raises(ValueError):
        null_cost(rows)


def test_factorial_preserves_cut_and_rejects_duplicate():
    from tools.v13 import future_head_audit as audit

    games = [
        dict(
            training_seed=s,
            lane=k,
            rank=j,
            treatment=m,
            q_seat=seat,
            seed=h.search_seed(k, j),
            result="D",
            turns=1,
        )
        for s, k, j, m in h.schedule()
        for seat in (1, -1)
    ]
    games[0]["result"] = "C"
    summary = audit.analyze(games)
    assert summary["OO"]["all"]["total"]["C"] == 1
    lo, hi = audit.contrast(summary)["all"]["joint"]
    assert lo < 0 < hi
    games[-1] = games[1].copy()
    with pytest.raises(ValueError):
        audit.analyze(games)


def test_distinct_routes_same_network_pair():
    seed = h.SEEDS[0]
    ckpts = {f"{seed}-visit.pt": "a" * 64, f"{seed}-proof.pt": "b" * 64}
    keys = {h.fingerprint(h.binding(seed, m, ckpts)) for m in h.TREATMENTS}
    assert len(keys) == 4
    ckpts[f"{seed}-visit.pt"] = "e" * 64
    assert not keys.intersection(
        {h.fingerprint(h.binding(seed, m, ckpts)) for m in h.TREATMENTS}
    )


def test_exact_models():
    from tools.v13.future_head_exact import estimate

    games = [
        dict(training_seed=s, lane=k, rank=j, treatment=m, q_seat=seat, result="D")
        for s, k, j, m in h.schedule()
        for seat in (1, -1)
    ]
    games[0]["result"] = "C"
    z = estimate(games)
    assert z["joint"]["all"] == ["-1/168", "1/168"]
    assert z["joint"]["tictactoe"] == ["0", "0"]
    games[-1] = games[1].copy()
    with pytest.raises(ValueError):
        estimate(games)
