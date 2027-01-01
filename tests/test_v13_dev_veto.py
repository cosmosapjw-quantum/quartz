from tools.v13.dev_veto import loss_witness
import pytest


def test_reply_enumeration_and_sign():
    def read(h):
        if len(h) == 1:
            return dict(player=1, legal=[3, 7], finished=False)
        return dict(finished=True, outcome_p1=1 if h[-1] == 7 else -1)

    z = loss_witness(read, [], -1, 4)
    assert z["replies"] == [7] and z["checked"] == 2
    with pytest.raises(ValueError):
        loss_witness(read, [], 1, 4)


def test_draw_is_not_opponent_win():
    assert loss_witness(lambda _: dict(finished=True, outcome_p1=0), [], 1, 3) == dict(
        terminal=0, replies=[], checked=0
    )
