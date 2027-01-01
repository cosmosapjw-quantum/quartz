import pytest
from tools.v13 import paid_continue as h


def test_count():
    b = h.Controller("uncertainty", 4)
    for i in range(5):
        x = dict(short=dict(root_value=0.4, chosen_idx=0), legal=[0, 1], moves=[])
        ticket = b.request(x)
        b.finish(1 if ticket["buy"] else 0)
        if i == 4:
            assert not ticket["buy"]
    assert b.i == 5 and not b.b
    with pytest.raises(ValueError):
        b.request(x)


def test_unpaid():
    b = h.Controller("uncertainty", 2)
    x = dict(short=dict(root_value=0, chosen_idx=0), legal=[0, 1], moves=[])
    assert b.request(x)["buy"]
    b.finish(1)
    assert not b.request(x)["buy"]
    with pytest.raises(ValueError):
        b.finish(1)
