from itertools import product

import numpy as np
import pytest

from tools.v13 import future_sign as f


def test_selected_arm_expectation_and_sign():
    for h, k in product(range(-2, 3), repeat=2):
        x, y = f.credit(1, h), f.credit(0, k)
        assert x + y == 2 * (h - k)
        assert (x - y) ** 2 == 4 * (h + k) ** 2
    with pytest.raises(ValueError):
        f.credit(2, 1)


def test_split():
    for fam in f.FAMILIES:
        train = f.train_lanes(fam)
        assert all(f.g.family(k) != fam for k in train)
        assert set(train) | set(f.g.split(fam)[1]) == set(f.c.LANES)
    with pytest.raises(ValueError):
        f.train_lanes("othello6")


def test_odd_observer_and_masks():
    x = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3], [0.0, 0.0, 0.0]])
    for mode in f.MODES:
        z = f.mask(x, mode)
        y = f.predict(z, np.ones((28, 3)), np.ones((1, 28)))
        assert y[0] == -y[1] and y[2] == 0
        if mode in ("u", "fixed"):
            assert np.all(z[:, 2] == 0)
    with pytest.raises(ValueError):
        f.mask(x, "invalid")


def test_nonanticipation():
    # The readout must see only the first prefix and the mature purchase history.
    cal = f.c.calibration()
    rows = []
    for z in cal:
        a = {k: z["short"][k] for k in f.b.FIELDS}
        a["sims_total"] = 48
        rows.append(
            dict(
                obs=dict(moves=z["moves"], legal=z["legal"], short=a),
                action=a["chosen_idx"],
            )
        )
        if len(rows) == 6:
            break
    assert len(rows) == 6
    for index in (1, 3, 5):
        rows[index].pop("action")
    for index in (2, 4):
        rows[index]["obs"] = rows[0]["obs"]
        rows[index]["action"] = rows[0]["action"]
    xx, _, _ = f.play(rows, "reentry", lambda i, x: True)
    assert np.allclose(xx[0], xx[1])
    rows[0]["obs"]["short"]["future"] = 1
    with pytest.raises(ValueError):
        f.play(rows, "reentry", lambda i, x: True)


def test_conditional_exposure():
    from tools.v13.future_sign_audit import exposure

    assert exposure([(1, 0), (0, -2), (0, 0)]) == dict(
        zero_probability="1/4", expected_nonzero=1.0, variance_sum=5
    )
    assert exposure([(1, 1)])["variance_sum"] == 4
    assert exposure([(1, -1)])["variance_sum"] == 0
