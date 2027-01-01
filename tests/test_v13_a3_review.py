import json
import itertools
import pytest
from tools.v13 import a3_review as r
from tools.v13.dev_replay import digest


def read(name):
    return json.loads((r.pkg.REPORT / (name + ".json")).read_text())


def test_reconstruct_screen():
    panel = read("CLOCK")
    review = read("REVIEW")
    assert review["panel"] == digest(r.pkg.REPORT / "CLOCK.json")
    assert review["source"] == digest(r.Path(r.__file__))
    s = r.uncertainty(panel["results"])
    assert s == pytest.approx(review["screen"])
    assert s["score_p05"] > 0.45 > s["timely_p05"]
    assert s["ratio_p95"] > 1 > review["thresholds"]["logical_upper"]
    assert not review["independent"] and not review["propose"]
    assert review["candidate"]["checkpoint"] == read("DELIVERY")["models"]["TR"]


def test_no_duplicate_games():
    x = read("CLOCK")["results"]
    with pytest.raises((AssertionError, ValueError, RuntimeError), match="records"):
        r.uncertainty([x[0]] + x[:-1])


def test_live_panel_separate():
    x = read("LIVE")
    assert x["post_hoc"] is True and x["zip"] == digest(r.pkg.ZIP)
    assert x["source"] == digest(r.pkg.BASE / "tools/v13/a3_live.py")
    assert len(x["results"]) == 60
    assert {(z["lane"], z["i"], z["side"], z["fast"]) for z in x["results"]} == set(
        itertools.product(r.rt.CAP, range(3), (-1, 1), (True, False))
    )
    for fast, key in [(False, "baseline"), (True, "first")]:
        rows = [z for z in x["results"] if z["fast"] is fast]
        y = x[key]
        for k in ("gpu", "rows", "sims", "ns", "score", "turns", "late", "shortcut"):
            assert y[k] == sum(z[k] for z in rows)
        assert y["timely"] == sum(z["score"] for z in rows if not z["late"])
        assert y["wdl"] == [sum(z["score"] == s for z in rows) for s in (1, 0.5, 0)]
    assert x["first"]["shortcut"] == 67
    assert x["baseline"]["shortcut"] == 0
