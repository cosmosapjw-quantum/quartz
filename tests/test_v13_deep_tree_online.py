import numpy as np
import pytest
from tools.v13 import deep_tree_online as a


def test_opportunity():
    x = a.opportunity([0.0, 2.0], 3)
    assert x[2, 1] == 1 and x[3, 1] == 1.5 and x[3, 2] == 0.5
    assert a.buy(2, 1, 0, x) is False
    assert a.buy(2, 1, 2, x) is True
    assert a.buy(1, 0, 99, x) is False
    assert a.buy(1, 1, -99, x) is True
    with pytest.raises(ValueError):
        a.buy(1, 2, 0, x)
    with pytest.raises(ValueError):
        a.opportunity([np.nan], 3)


def test_strict_quota_and_equal_tie_schedule():
    for values in ([0.0], [-1.0, 0.0, 2.0]):
        z = a.opportunity(values, 84)
        for sequence in (np.ones(84), -np.ones(84), np.zeros(84)):
            b = 42
            picked = []
            for i, s in enumerate(sequence):
                chosen = a.buy(84 - i, b, s, z)
                picked.append(chosen)
                b -= chosen
            assert b == 0
            if values == [0.0] and not sequence.any():
                assert picked == [True, False] * 42


def test_no_feedback_until_delay():
    nn = np.full((256, 28), 0.5)
    state = dict(
        moves=[1],
        legal=[0, 2],
        short=dict(
            blocks=2,
            gpu_blocks=1,
            root_value=0,
            sims_total=32,
            chosen_idx=0,
            visit_probs=[[0, 1.0]],
        ),
    )
    policy = a.Policy("first", [dict(state, long=state["short"])] * 84, nn)
    for i, expected in enumerate((0, 0, 0, 0, 1, 1, 2)):
        w = policy.decide(state)
        assert w["buy"] == (i % 2 == 0)
        assert policy.bank.n == expected
        policy.publish(w, state, dict(state["short"], chosen_idx=2 if w["buy"] else 0))
    with pytest.raises(ValueError):
        policy.decide(dict(state, long=state["short"]))


def test_serial_socket(tmp_path):
    import socket

    path = str(tmp_path / "s")
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as peer:
        a.bind_serial(server, path)
        peer.connect(path)
        with server.accept()[0] as accepted:
            accepted.sendall(b"1")
            assert peer.recv(1) == b"1"
