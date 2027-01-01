import pytest
from tools.v13.online_score import summarize, paired


def test_loss_difference():
    assert paired([1, -2, 0, -1], [True, False, False, True]) == (1.0, -1.0, 2)
    with pytest.raises(ValueError):
        paired([1, 0], [True, True])


def test_odd_excluded_only_after_pairing():
    rows = [
        dict(lane="hex5", s=1, t=t, work=dict(real_rows=2, slots=12), active=True)
        for t in (0, 2, 0)
    ]
    a = summarize(rows, [True, False, True])
    assert (
        a["loss"] == 1
        and a["completed"] == 1
        and a["uniform"] == 2
        and a["work"]["sims"] == 368
    )
    assert a["odd"] == 1 and a["paid"] == 2
