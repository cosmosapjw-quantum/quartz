import json
from pathlib import Path
from tools.v13 import a4_data as a


def test_schedules():
    x = json.loads((a.DOC / "opens.json").read_text())
    y = json.loads((a.DOC / "DATA.json").read_text())
    assert y["source"] == a.digest(Path(a.__file__))
    assert y["opens"] == a.fingerprint(x)
    assert x["protocol"] == a.digest(a.DOC / "PROTOCOL.md")
    for k in a.LANES:
        assert len(x["groups"][k]) == 96
        for i in (0, 71, 72, 95):
            assert a.group(k, i) == x["groups"][k][i]


def test_drop_cross_group_before_selection():
    r = dict(
        lane="hex5",
        gid=1,
        role="train",
        orbit="X",
        sims=16,
        bounds=[],
        exact_nodes=5,
        gain="1",
        strict=True,
        distinct=False,
    )
    for other in (dict(r, gid=80, role="eval"), dict(r, gid=2, gain="0")):
        assert not a.select([r, other], {"hex5": set()})[1]
    assert not a.select([r], {"hex5": {"X"}})[1]
    assert a.select([r, r], {"hex5": set()})[1] == [r]


def test_exact_transport():
    rows = json.loads((a.DOC / "rows.json").read_text())
    assert len(rows) == 470
    for r in rows:
        p, z = a.prev.targets(r["visits"], r["bounds"])
        values = {i: v for i, v, w in r["bounds"] if v == w}
        assert len(values) == len(r["bounds"])
        assert all(z[k] == r[k] for k in z)
        gain = sum(
            (p["TR"].get(i, 0) - p["CC"].get(i, 0)) * v for i, v in values.items()
        )
        assert gain == a.Fraction(r["gain"]) > 0
        assert r["value"] == max(values.values())
        if z["strict"]:
            assert values[r["corrected"]] == r["value"] > values[r["original"]]
