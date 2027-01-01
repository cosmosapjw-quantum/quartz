from itertools import product
import pytest
from tools.v13 import alpha_play as run, alpha_play_plan as p
from tools.v13 import dev_replay as d


def test_design():
    data = p.read(p.PLAN)
    assert d.digest(p.PLAN) == run.PIN
    assert len({a["opening_hash"] for v in data["ops"].values() for a in v}) == 27
    n = 0
    for seed, k, j in product(p.SEEDS, d.GAMES, range(3)):
        gates = ("proof", "veto") if k in p.NATIVE else ("raw",)
        entries = p.schedule(seed, k, j)
        assert sorted(entries) == sorted(product(p.MODELS, gates, (1, -1)))
        assert run.other(k) == gates[0]
        n += len(entries)
    assert n == 756


@pytest.mark.parametrize(
    "k,g", [("hex5", "veto"), ("othello6", "proof"), ("chess", "raw")]
)
def test_clock(k, g):
    req = run.request(k, [], 1, g)
    assert req.get("gq4", "raw") == g
    assert req["budget_us"] == 8000 and req["budget_reserve_us"] == 1250
    assert (
        req["budget_scope"] == "request"
        and req["hard_budget"]
        and "virtual_clock_blocks" not in req
    )


@pytest.mark.parametrize(
    "k,g", [("chess", "proof"), ("hex5", "raw"), ("hex5", "unsafe")]
)
def test_reject(k, g):
    with pytest.raises(ValueError):
        run.request(k, [], 2, g)


def test_worker_fence(monkeypatch):
    from types import SimpleNamespace
    from io import BytesIO
    from unittest.mock import MagicMock

    peer = MagicMock()
    peer.__enter__.return_value = peer
    peer.makefile.side_effect = lambda _: BytesIO(
        b'{"weights_sha256":"sequence","protocol":"QZ173"}\n'
    )
    monkeypatch.setattr(run.socket, "socket", lambda *_: peer)
    run.drain(SimpleNamespace(weights_sha256="sequence", sock_path="/sample"))
    assert peer.connect.call_count == 2
    with pytest.raises(ValueError):
        run.drain(SimpleNamespace(weights_sha256="other", sock_path="/sample"))
