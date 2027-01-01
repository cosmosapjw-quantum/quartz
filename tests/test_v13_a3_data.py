from fractions import Fraction
import json
import pytest
from tools.v13 import a3_data as a, a3_endings as e


def test_full_panel():
    v = json.loads((a.DOC / "DATA.json").read_text())
    rows = json.loads((a.DOC / "rows.json").read_text())
    assert a.fingerprint(rows) == v["panel"]
    assert a.digest(a.DOC / "opens.json") == v["opens"]
    assert len({(r["lane"], r["orbit"]) for r in rows}) == 209
    for r in rows:
        assert (r["gid"] < 72) == (r["role"] == "train")
        pi, b = a.targets(r["visits"], r["bounds"])
        assert all(r[k] == x for k, x in b.items())
        assert sum(pi["TR"].values()) == 1 and Fraction(r["gain"]) > 0
        if r["strict"]:
            values = {i: x for i, x, y in r["bounds"] if x == y}
            assert len(values) == len(r["bounds"])
            assert (
                values[r["original"]] < values[r["corrected"]] == max(values.values())
            )
    assert [
        sum(r["strict"] for r in rows if r["role"] == role)
        for role in ("train", "eval")
    ] == [22, 9]


def test_non_improvement_and_pass():
    b = [[0, -1, 1], [1, -1, -1]]
    p, r = a.targets([[0, 0.5], [1, 0.5]], b)
    assert r["original"] is None and not r["strict"] and p["CC"] == p["TR"]
    assert e.vacant("othello6", [36, 3]) == 31
    assert e.vacant("othello8", [1, 64, 64]) == 59
    assert e.vacant("gravity_connect4", [1, 1, 1]) == 39
    with pytest.raises(ValueError):
        a.targets([[0, 1], [1, 1]], b)
    with pytest.raises(ValueError):
        a.targets([[0, 0.5], [0, 0.5]], b)
