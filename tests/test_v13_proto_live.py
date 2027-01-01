import pytest
from tools.v13 import proto_live as p


def test_balance():
    for i in range(4):
        assert p.schedule(i, 0) == p.schedule(i, 1)[::-1]
    assert len({p.schedule(i, 0)[0] for i in range(4)}) == 4


def test_omitted():
    row = dict(
        proof={"bounds": [[0, -1, -1], [1, -1, 1], [2, -1, 1]]},
        first=0,
        call={"response": {"chosen_idx": 0, "visit_probs": [[0, 0.8], [1, 0.2]]}},
        probes=[[1, 2, [[2, -1, 1]]]],
        mode="fast4",
    )
    assert p.resolve(row, [0, 1, 2]) == 1
    row["probes"] = []
    with pytest.raises(ValueError):
        p.resolve(row, [0, 1, 2])
