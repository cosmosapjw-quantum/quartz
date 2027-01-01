from types import SimpleNamespace
import os
from pathlib import Path

import pytest

from tools.v13 import a6_rules as r


@pytest.mark.parametrize("square,targets", [(49, (56, 57, 58)), (9, (0, 1, 2))])
def test_all_promotions_distinct(square, targets):
    ids = {
        r.index(
            SimpleNamespace(from_square=square, to_square=target, promotion=promotion)
        )
        for target in targets
        for promotion in range(2, 6)
    }
    assert len(ids) == 12 and min(ids) >= 0 and max(ids) < 4672
    assert set(range(square * 73 + 64, square * 73 + 73)).issubset(ids)


def test_zero_move_and_invalid_geometry_rejected():
    for target in (0, 25):
        with pytest.raises(ValueError):
            r.index(SimpleNamespace(from_square=0, to_square=target, promotion=None))


def test_repeat_after_irreversible_and_history():
    chess = pytest.importorskip("chess")
    b = chess.Board()
    occ = []
    for move in "e2e4 g8f6 g1f3 f6g8 f3g1".split():
        occ.append(tuple(b.occupied_co))
        b.push_uci(move)
    x = r.planes(b, occ)
    assert x[12].all() and x[13].all()
    assert x[14, 62] and x[15, 21] and x[16, 45] and x[17, 21]
    assert not x[35].any()


def test_adversarial_states_on_release():
    path = os.environ.get("A6_CHESS_BIN")
    if not path:
        pytest.skip("set A6_CHESS_BIN to a revision 2 engine")
    import chess
    from collections import Counter

    with r.engine(Path(path)) as rpc:
        for fen in r.FENS.values():
            r.replay(rpc, chess.Board(fen), [], Counter(), dict(fen=fen))
        x = rpc("open", lane="chess", include_features=True)
        x["raw_planes"][0] = 1.0
        with pytest.raises(ValueError, match="planes"):
            r.verify(x, chess.Board(), [], Counter())
        x = rpc("open", lane="chess", include_features=True)
        x["legal"].append(x["legal"][0])
        with pytest.raises(ValueError, match="legal"):
            r.verify(x, chess.Board(), [], Counter())
        x = rpc("open", lane="chess", include_features=True)
        with pytest.raises(ValueError, match="STALE_STATE_VERSION"):
            rpc("step", session_id=x["session_id"], state_version=1, action="e2e4")
        with pytest.raises(ValueError, match="ILLEGAL_ACTION"):
            rpc("step", session_id=x["session_id"], state_version=0, action="e2e5")
        y = rpc("inspect", session_id=x["session_id"], include_features=True)
        assert x["feature_digest"] == y["feature_digest"] and y["state_version"] == 0
