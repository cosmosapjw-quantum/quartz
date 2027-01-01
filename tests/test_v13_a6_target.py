import pytest
from quartz import target_pool as t, panel_elo as pe


def fixture(n=10, score=1):
    h = pe._digest
    spec = dict(
        game="toy",
        period="2027",
        clock="paired",
        pool="offline test",
        target=1000,
        rules="v1",
        sampling="synthetic",
    )
    roster = [
        dict(
            opponent=h(["h", i]),
            opening=h(["p", i]),
            rating=1000,
            human=True,
            established=True,
        )
        for i in range(n)
    ]
    c = h("candidate")
    raw = [
        [
            dict(
                seat=s,
                opponent=u["opponent"],
                opening=u["opening"],
                record=h([s, i]),
                candidate=c,
                spec=h(spec),
                score=score,
            )
            for s in (1, -1)
        ]
        for i, u in enumerate(roster)
    ]
    reg = t.registration(spec, roster, c, 1, None)
    return dict(
        spec=spec,
        attempts=[dict(candidate=c, roster=roster, results=raw)],
        witness=[dict(registration=reg, receipt=h([reg, raw]))],
        exclusions=[],
    )


def test_equal_or_trivial_not_passed():
    assert t.audit(**fixture(score=0.5))["first_crossing"] is None
    assert t.audit(**fixture(n=2))["first_crossing"] is None
    assert t.audit(**fixture())["first_crossing"]["attempt"] == 1
    assert t.audit(**fixture())["absolute_elo"] is None


@pytest.mark.parametrize(
    "key,bad",
    [("rating", 1001), ("rating", 999), ("established", False), ("human", False)],
)
def test_ineligible(key, bad):
    z = fixture()
    z["attempts"][0]["roster"][0][key] = bad
    with pytest.raises(ValueError):
        t.audit(**z)


def test_input_integrity():
    z = fixture()
    z["exclusions"].append(z["attempts"][0]["roster"][1]["opening"])
    with pytest.raises(ValueError):
        t.audit(**z)
    z = fixture()
    z["attempts"][0]["results"][1][1]["score"] = 0.5
    with pytest.raises(ValueError):
        t.audit(**z)
    with pytest.raises(ValueError):
        t.audit({}, [], [], [])
