import pytest
from tools.v13 import online_policy as p


def row(q):
    return dict(
        legal=[0, 1],
        moves=[2],
        short=dict(
            sims_total=48, root_value=q, chosen_idx=0, visit_probs=[[0, 0.6], [1, 0.4]]
        ),
    )


def test_odd_and_prefix():
    for mode in p.MODES:

        def run(seq):
            ctrl = p.Pair(mode)
            tickets = []
            for v in seq:
                x = ctrl.request(row(v))
                ctrl.finish(int(x["buy"]))
                tickets.append(x)
            return tickets

        a = run([0, 1, 1, 0.3, 0, 1, 0, 1, 1, 0, 1])
        assert run([0, 1, 1, 0.3, 0]) == a[:5]
        assert all(a[i]["buy"] != a[i + 1]["buy"] for i in range(0, 10, 2))
        assert all(x["observed"] <= max(0, i // 2 - 1) for i, x in enumerate(a))
        if mode == "u":
            assert [x["buy"] for x in a[:5]] == [True, False, False, True, True]
        if mode == "reentry":
            assert a[4]["observed"] == 1


def test_bad_inputs():
    for x in [
        dict(row(0), next_value=1),
        row(1.1),
        row(float("nan")),
        dict(row(0), short=dict(row(0)["short"], gain=0)),
    ]:
        with pytest.raises(ValueError):
            p.Pair("u").request(x)
    c = p.Pair("second")
    c.request(row(0.9))
    with pytest.raises(ValueError):
        c.request(row(0.8))
    with pytest.raises(ValueError):
        c.finish(1)


def test_crossfit():
    assert p.threshold([1.0, -1.0], 0) == 0
    assert p.threshold([0.5], 3) == 0.5
