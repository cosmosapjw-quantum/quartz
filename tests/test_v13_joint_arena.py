import numpy as np
import pytest
from tools.v13 import joint_arena as j


def test_no_previous_turn_leakage():
    root = np.zeros(49, dtype=np.int8)
    root[[0, 24]] = 1
    root[5] = -1
    z = np.zeros((17, 49), dtype=np.float32)
    z[1, [6, 5]] = 1
    z[0, [0, 24]] = 1
    z[16] = 1
    legal = np.flatnonzero(z[:2].sum(0) == 0).tolist()
    x = j.board_history(root, z, legal)
    assert (x[0::2][:8, 24] == 1).all()
    assert x[1, 6] == 1 and (x[3:16:2, 6] == 0).all()
    assert (x[1:16:2, 5] == 1).all()
    with pytest.raises(ValueError):
        j.board_history(-root, z, legal)
    with pytest.raises(ValueError):
        j.board_history(root, z, [6])


def test_protocol():
    assert len(j.schedule("EXIT1")) == 192
    assert len(j.schedule("Gen2-174")) == 48
    for name in j.MODELS:
        assert len(set(j.schedule(name))) == len(j.schedule(name))
    with pytest.raises(ValueError):
        j.schedule("BAD")


def test_independent_fast_proof_and_refutation():
    from tools.v13 import joint_arena_audit as a

    b, n = a.bounds({22, 23}, {1, 2})
    assert [24, 1, 1] in b and n > 0
    b, n = a.bounds({0, 1, 2}, {8, 9, 10})
    assert [3, 1, 1] in b and [4, -1, -1] in b
    assert a.first(b) == 3
    b, n = a.bounds({12, 23, 29}, {8, 9, 10})
    assert a.first(b) == 0  # Every action concedes an immediate reply.
    b, n = a.bounds({12, 23, 29}, {7, 8, 9})
    assert a.first(b) == 10
    assert a.first([[0, -1, 1], [1, -1, 1]]) is None


def test_no_zero_pass():
    from tools.v13 import joint_arena_audit as a

    with pytest.raises(ValueError):
        a.bill(
            dict(
                it=0,
                rows=0,
                slots=0,
                ec=0,
                nb=0,
                elapsed=5,
                native_stop=True,
                batches=[],
                skipped=False,
                arm="Q",
            ),
            False,
        )


def test_fork_beyond_current_certificate():
    from tools.v13 import joint_arena_audit as a

    # Two adjacent opponent stones can form an open three on the next move.
    x, y = {0, 8}, {22, 23}
    assert [12, -1, 1] in a.bounds(x, y)[0]
    assert a.exposed(x, y, 12)
    assert not a.exposed(x, y, 24)


def test_shared_trajectory_contrast():
    from tools.v13 import joint_arena_audit as a

    batch = [
        dict(key=[i, "GQ", "Q", black], moves=[dict(seed=i, best=0)], score=int(black))
        for i in range(24)
        for black in (False, True)
    ]
    assert a.divergence(batch) == {"identical": 24}
    batch[0]["score"] = 1
    with pytest.raises(ValueError):
        a.divergence(batch)
