"""Test the real host packer and training graph builder without a CUDA device."""

from types import SimpleNamespace
import numpy as np
import pytest

from tools.v13 import a3_rescore as r


def test_restore_pass_and_order():
    source = dict(
        lane="othello6", player=-1, moves=[1, 36, 2], legal=[7, 3], values=[1, -1]
    )
    state = dict(lane="othello6", player=-1, legal=[3, 7], finished=False)
    features, labels = r.restore(source, state)
    assert labels == [-1, 1]
    assert features["ply"] == 3
    assert "ply" not in state
    for patch in (dict(ply=2), dict(finished=True), dict(legal=[7]), dict(player=1)):
        with pytest.raises(ValueError):
            r.restore(source, dict(state, **patch))


@pytest.mark.parametrize(
    "lane,n_actions,channels,legal",
    [
        ("othello6", 37, 4, [36]),
        ("othello8", 65, 4, [56, 63]),
        ("gravity_connect4", 7, 2, [0, 4, 5]),
        ("hex5", 25, 2, [3, 19, 7]),
        ("gomoku7", 49, 17, [2, 7]),
    ],
)
def test_phase_matches_deployed_inputs(monkeypatch, lane, n_actions, channels, legal):
    from tools.v13 import worker_v13
    import model168
    from worker170 import GraphTier, Q

    assert worker_v13.Worker170.__module__ == "worker170"
    # Replace only the final transfer. Both host feature constructors remain intact.
    monkeypatch.setattr(
        model168, "torch", SimpleNamespace(as_tensor=lambda x, device: np.asarray(x))
    )
    meta = Q.LANE_META[lane]
    n = meta["rows"] * meta["cols"]
    planes = np.zeros(channels * n, dtype=np.float32)
    sample = dict(
        lane=lane,
        player=1,
        n_actions=n_actions,
        planes=planes.tolist(),
        legal=[1],
        ply=0,
    )
    planes[0] = 1
    rows = [
        dict(sample, player=-1, legal=legal, planes=planes.tolist(), ply=21),
        dict(sample, legal=legal[-1:], ply=22),
    ]
    b = model168.batch(rows)
    opening = model168.batch([sample])
    shape = b.pop("E")
    assert opening.pop("E") == shape

    def check():
        r.check_packer(lane, rows, b, opening, shape, meta, GraphTier.pack_and_copy)

    check()
    b["G"][0, 1] = 0
    with pytest.raises(ValueError, match="worker mismatch"):
        check()
