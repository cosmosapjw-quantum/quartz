import json
import pytest
from tools.v13.a5_value import DOC, width, fingerprint, describe


def test_exact_and_side():
    r = dict(bounds=[[1, -1, -1], [2, -1, -1]], value=-1, player=-1, moves=[4])
    assert width(r) == 0
    assert width(dict(r, bounds=[[1, 1, 1], [2, -1, -1]], value=1)) == 2
    assert describe([r | dict(lane="hex5", role="eval")])[0][-1] == 1
    for change in [
        dict(bounds=[]),
        dict(bounds=[[1, -1, 1]]),
        dict(bounds=[[1, -1, -1]] * 2),
        dict(player=1),
        dict(value=1),
    ]:
        with pytest.raises((ValueError, RuntimeError, AssertionError)):
            width(r | change)


def test_held_out():
    v = json.loads((DOC / "VALUE.json").read_text())
    ops = json.loads((DOC / "OPEN.json").read_text())
    assert v["n"] == sum(v["summary"].values()) == sum(x[-1] for x in v["strata"])
    assert v["openings"] == fingerprint(ops)
    assert len(ops) == 9
    for k, items in ops.items():
        assert (
            len({o["opening_hash"] for o in items})
            == len(items)
            == (19 if k == "chess" else 3)
        )
