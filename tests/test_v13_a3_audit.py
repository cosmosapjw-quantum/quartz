"""Synthetic controls for the matched clock audit."""

import pytest

from tools.v13 import a3_audit as a


def turn(which="candidate", n=1):
    return dict(
        ply=2,
        side=which,
        first=n,
        action=n,
        visits=str(n),
        work=dict(logical_blocks=n),
        ns=a.CAP,
    )


def game(k, result, late=0):
    return dict(lane=k, result=result, late=late, trace=[turn(), turn("opponent", 2)])


def test_family_scores_and_timeouts():
    rows = [game("othello6", "D"), game("othello8", "C", 1), game("chess", "W", 1)]
    assert a.score(rows) == [0.625, 0.875]
    assert a.score(rows, True) == [0.125, 0.125]
    z = a.metrics(rows, rows)
    assert z["wdlc"] == [1, 1, 0, 1] and z["late_games"] == 2
    assert z["logical_ratio"] == 0.5 and z["logical_vs_OO"] == 1
    assert z["family_per_move"]["ratio"] == 0.5


def test_unknown_on_time_interval():
    assert a.score([game("chess", "C")], True) == [0, 1]
    assert a.score([game("chess", "C", 1)], True) == [0, 0]
    assert a.prior.clock([a.CAP, a.CAP + 1])["late"] == 1


def test_first_mismatch():
    x = turn()
    y = turn("opponent", 2)
    z = dict(y, action=1)
    assert a.divergence([x], [x]) == dict(side="identical")
    row = a.divergence([x, y], [x, z])
    assert row["proposal_equal"] and row["visits_equal"]
    assert row["side"] == "opponent"
    for seq in ([x, x], [x]):
        with pytest.raises(ValueError):
            a.divergence([x, y], seq)


def pair():
    state = [1, 0.1, [[1, 1]], 1, 16, 1, None, [2], [[2, 12]]]
    return dict(OO=dict(time=1, state=state), ref=dict(time=2, state=state.copy()))


def test_matched_fixed():
    p = pair()
    z = a.fixed([p])
    assert z["reduction"] == 0.5 and z["faster"] == 1 and z["sims_per_arm"] == 16
    p["ref"]["state"][1] = 0.2
    with pytest.raises(ValueError):
        a.fixed([p])


@pytest.mark.parametrize(
    "bad", [(1, 12), (0, 1), (13, 12), (49, 48), (-1, 1), (True, 1)]
)
def test_reject_wrong_tiers(bad):
    with pytest.raises(ValueError):
        a.check_batches([bad[0]], [list(bad)])


def payload():
    return dict(
        expired=0,
        response=dict(
            gpu_blocks=2,
            late_dropped=0,
            iters=16,
            sims_total=16,
            blocks=1,
            optional_skipped=0,
            request_deadline_miss=False,
        ),
        work=dict(
            requests=[3],
            graphs=[[3, 12]],
            variant="native",
            uniform_rows=0,
            offered=3,
            real_rows=3,
            slots=12,
        ),
    )


def test_ledger_uncertainty():
    row = payload()
    w = a.work(row)
    assert w["cache_min"] == w["cache_max"] == 1
    row["response"]["late_dropped"] = 1
    w = a.work(row)
    assert w["cache_min"] == 1 and w["cache_max"] == 2
    row["expired"] = 1
    w = a.work(row)
    assert w["cache_min"] == w["cache_max"] == 1


@pytest.mark.parametrize("key", ["offered", "real_rows", "slots", "uniform_rows"])
def test_inconsistent_work(key):
    row = payload()
    row["work"][key] += 1
    with pytest.raises(ValueError):
        a.work(row)
