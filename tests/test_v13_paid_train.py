from tools.v13 import paid_train as t
import pytest


def test_value_orientation_and_ties():
    v = t.score(
        [[-1, 1], [0, 0], [0, 1]], [[0.75, 0.25], [0.5, 0.5], [0.25, 0.75]], [1, 0, 0]
    )
    assert v["regret"] == 2
    assert v["soft"] == pytest.approx(1.75 / 3)
    assert v["mse"] == pytest.approx(1 / 3)
    assert v["vary"] == 2 and v["miss"] == 1


@pytest.mark.parametrize("pi", [[-0.1, 1.1], [1.5, 0.5], [1], [float("nan"), 1]])
def test_bad_probability(pi):
    with pytest.raises(ValueError):
        t.score([[0, 1]], [pi], [0])


def test_matching():
    fits = [
        dict(
            seed=s,
            treatment=m,
            initial="init",
            order="x",
            steps=255,
            verified_reload=True,
            checkpoint=f"{m}-{s}",
        )
        for s in t.SEEDS
        for m in t.f.MODES
    ]
    t.match(fits)
    for kw in (
        dict(order="y"),
        dict(initial="y"),
        dict(steps=254),
        dict(verified_reload=False),
    ):
        with pytest.raises(ValueError):
            t.match([dict(fits[0], **kw), *fits[1:]])


def test_macro_weighting():
    rows = {
        "othello6": dict(n=1, regret=1, soft=1, mse=0),
        "othello8": dict(n=1, regret=1, soft=1, mse=0),
        "hex5": dict(n=2, regret=0, soft=0, mse=1),
    }
    assert t.aggregate(rows)["macro"]["regret"] == 0.5


def test_oracle_action_not_index():
    from tools.v13 import paid_train_audit as a

    q = dict(player=-1, legal=[9, 7], values=[1, -1])
    state = dict(player=-1, legal=[7, 9], finished=False)
    assert a.ordered_values(q, state) == [-1, 1]
    for change in (dict(player=1), dict(finished=True), dict(legal=[7, 7])):
        with pytest.raises(ValueError):
            a.ordered_values(q, dict(state, **change))


def test_epoch_duplication():
    from tools.v13 import paid_train_audit as a

    with pytest.raises(ValueError):
        a.verify_order([(0, "tictactoe", [0])] * 255)


def test_native_lane_and_orbit_filter(tmp_path):
    import json
    from types import SimpleNamespace

    keys = ["othello6", "othello8", "gomoku7", "gravity_connect4", "hex5"]

    class Encoder:
        def __init__(self, *args):
            pass

        def read(self, k, moves):
            return dict(lane=k, player=1, finished=False, legal=[7, 1], case=moves[0])

        def close(self):
            pass

    def batch(rows):
        assert all("lane" in x and "values" not in x for x in rows)
        return {}

    learn = SimpleNamespace(
        PlanesEncoder=Encoder,
        build_batch=batch,
        symmetry_orbit_key_v174=lambda k, x: (k, x["case"]),
    )
    p = tmp_path / "example.jsonl"
    p.write_text(
        "".join(
            json.dumps(
                dict(
                    lane=keys[i % 5],
                    player=1,
                    moves=[i % 10],
                    legal=[1, 7],
                    values=[1, -1],
                )
            )
            + chr(10)
            for i in range(1280)
        )
    )
    _, labels, count = t.exact(learn, {keys[0]: [dict(case=0)]}, p, tmp_path)
    assert (count["kept"], count["train"], count["repeat"]) == (9, 128, 1143)
    assert all(y == [-1, 1] for stream in labels.values() for y in stream)
