from tools.v13.fusion_queries import canonical, ttt, signals


def test_all_orbits():
    records = list(ttt())
    assert len(records) == 627
    assert len({canonical(r["moves"]) for r in records}) == 627
    assert canonical([0, 4, 3]) == canonical([2, 4, 1])


def test_gauge_and_hidden_outcome():
    z = dict(
        root_value=-0.2, visit_probs=[[0, 0.6], [2, 0.4]], sims_total=20, chosen_idx=0
    )
    a = signals(z, 3, 2)
    assert len(a) == 8 and set(a) <= {0, 1}
    assert a == signals(
        dict(z, visit_probs=[[8, 0.4], [7, 0.6]], chosen_idx=7, terminal_z=1), 3, 2
    )
