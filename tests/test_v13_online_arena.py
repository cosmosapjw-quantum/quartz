import pytest
from tools.v13 import online_arena as a


def test_matched_schedule():
    cells = a.schedule()
    assert len(cells) == len(set(cells)) == 162
    assert set(cells) == {
        (s, k, j, m)
        for s in a.SEEDS
        for k in a.GAMES
        for j in range(3)
        for m in a.TREATMENTS
    }
    assert len({a.search_seed(k, j) for _, k, j, _ in cells}) == 27
    with pytest.raises(ValueError):
        a.search_seed("hex5", 3)


def _all():
    return [
        dict(
            training_seed=s,
            turns=1,
            lane=k,
            rank=j,
            treatment=m,
            seed=a.search_seed(k, j),
            q_seat=seat,
            result="C" if k == "hex5" else "W" if seat == 1 else "L",
        )
        for s, k, j, m in a.schedule()
        for seat in (1, -1)
    ]


def test_cut_intervals():
    from tools.v13 import online_arena_audit as z

    x = z.analyze(_all())["mask"]
    assert x["all"]["total"]["C"] == 18
    assert x["all"]["macro"] == pytest.approx([3 / 7, 4 / 7])
    assert x["no_hex"]["macro"] == [0.5, 0.5]
    assert x["no_hex"]["total"]["n"] == 144


@pytest.mark.parametrize(
    "key,bad",
    [
        ("seed", 99),
        ("rank", 3),
        ("training_seed", 4),
        ("treatment", "visit"),
        ("q_seat", 0),
        ("result", "A"),
    ],
)
def test_mutation(key, bad):
    from tools.v13 import online_arena_audit as z

    games = _all()
    games[0][key] = bad
    with pytest.raises(ValueError):
        z.analyze(games)


def test_family_means():
    from tools.v13 import online_arena_reader as x

    row = dict(n=1, regret=1, mse=0.5, soft=0.2)
    rows = dict(
        othello6=row,
        othello8=row,
        hex5=dict(row, regret=0),
        gomoku7=dict(row, regret=0),
    )
    metrics = x.metrics(rows)
    assert metrics["all"]["regret"] == pytest.approx(1 / 3)
    assert metrics["no_hex"]["regret"] == pytest.approx(1 / 2)
