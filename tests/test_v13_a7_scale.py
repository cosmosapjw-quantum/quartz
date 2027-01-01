import pytest
from quartz.evaluation import TrainingEvaluator
from quartz.panel_elo import _digest


def games():
    opponents = dict(random="coin", initial="A", incumbent="B")
    rows = []
    for agent, s in [("coin", 1.0), ("A", 0.0), ("B", 0.5), ("prev", 0.0)]:
        for seat in (1, -1):
            a, b = ("C", agent)[::seat]
            rows.append(
                dict(
                    game="generic",
                    protocol="same",
                    opening="x",
                    first=a,
                    second=b,
                    score_first=s if seat == 1 else 1 - s,
                )
            )
    return dict(
        game="generic",
        protocol="same",
        candidate="C",
        anchors=opponents,
        rolling="prev",
        rows=rows,
    )


def test_cancellation():
    v = TrainingEvaluator.evaluate(**games())
    assert v["panel"]["elo"] == 0
    d = v["stability"]
    assert d["without"]["random"]["score"] == 0.25
    assert d["random_saturated"] and d["parent_discordance"] is False
    assert d["range_all_mixtures"] == [0.0, 1.0]
    assert v["human_elo"] is None and not v["human_1000"]


def test_ladder():
    from quartz.stability import compare

    a = TrainingEvaluator.evaluate(**games())
    with pytest.raises(ValueError):
        compare(a, dict(a, panel_id=_digest("alternate")))
    with pytest.raises(ValueError):
        compare(a, a)


def test_real_ledger():
    from pathlib import Path
    import json
    from quartz.stability import assess

    p = Path(__file__).parents[1] / "docs/research/quartz-alpha6-20270101/CYCLE.json"
    ledger = json.loads(p.read_text())["ledger"]
    report = assess(campaign=True, **ledger)
    assert len(report["attempts"]) == 2
    assert report["attempts"][0]["stability"]["without"]["random"][
        "score"
    ] == pytest.approx(31 / 64)
    assert not report["attempts"][0]["stability"]["parent_discordance"]
