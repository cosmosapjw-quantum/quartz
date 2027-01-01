from collections import Counter
import itertools
from pathlib import Path
import pytest
from tools.v13 import a4_replay as p


def test_balanced():
    for k in p.d.GAMES:
        slots = list(p.schedule(k))
        assert len(slots) == 36 and set(slots) == set(
            itertools.product(range(3), p.ARMS, (-1, 1))
        )
        assert slots[0][1:] == slots[23][1:]


@pytest.mark.parametrize("field", ["actor", "seed", "request", "pre"])
def test_request_authentication(field):
    req = p.d.request("othello6", [8], p.d.A, 8111001, True, "wall")
    req["gq4"] = "veto"
    t = dict(actor="FAST", seed=req["seed"], request=p.fingerprint(req), ns=3, pre=1)
    p.verify_request(t, "othello6", [8], 1, "FAST")
    t[field] = 17
    with pytest.raises(ValueError):
        p.verify_request(t, "othello6", [8], 1, "FAST")


@pytest.mark.parametrize(
    "field", ["value", "cache_hit", "action", "nodes", "values", "model"]
)
def test_proof_tie_and_credit(field):
    board = bytes([1, 2] * 16 + [0, 0, 0, 0])
    vals = p.flat.table("othello6", board, 1)
    best = max(vals.values())
    i = min(a for a in vals if vals[a] == best)
    t = dict(
        actor="FAST",
        model=None,
        response=None,
        action=i,
        ns=1,
        pre=1,
        client_ns=1,
        exact=dict(
            cache_hit=False,
            skipped_search=True,
            nodes=20,
            source_nodes=20,
            value=best,
            values=[[i, q, q] for i, q in vals.items()],
        ),
    )
    assert p.proof(t, "othello6", board, 1)["exact_actions"] == len(vals)
    if field == "cache_hit":
        t["exact"][field] = True
    elif field == "values":
        t["exact"][field] = []
    elif field in ("model", "action"):
        t[field] = 999
    else:
        t["exact"][field] = 999
    with pytest.raises(ValueError):
        p.proof(t, "othello6", board, 1)


def test_unfinished_and_postterminal_errors():
    state = dict(finished=True, outcome_p1=1)
    assert p.outcome(state, "chess", 100, 300, -1, None) == "L"
    fail = dict(error="exception", ns=2, ply=100)
    with pytest.raises(ValueError):
        p.outcome(state, "chess", 100, 300, -1, fail)
    state["finished"] = False
    assert p.outcome(state, "chess", 100, 300, -1, fail) == "C"
    assert p.outcome(state, "chess", 300, 300, -1, None) == "C"
    with pytest.raises(ValueError):
        p.outcome(state, "chess", 100, 300, -1, None)


def test_cost_reaggregation():
    r = p.read(p.DOC / "REPLAY.json")
    assert r["source"] == p.digest(Path(p.__file__))
    assert r["flat"] == p.digest(Path(p.flat.__file__))
    assert r["contract"]["source"] == p.digest(
        Path(p.__file__).with_name("a4_clock.py")
    )
    assert r["contract"]["ops"] == p.fingerprint(p.read(p.DOC / "opens.json")["clock"])
    assert set(r["raw"]) == set(r["lanes"]) == set(p.d.GAMES)
    c = Counter()
    h = Counter()
    for group in r["by_arm"].values():
        for stats in group.values():
            h.update(stats)
    for x in r["lanes"].values():
        assert x["games"] == 36
        c.update(x)
    assert c == r["totals"] and c["games"] == 324
    assert c["turns"] == c["search"] + c["exact"]
    assert c["games"] == sum(c[z] for z in "WDLC")
    for k in (
        "turns",
        "search",
        "exact",
        "rows",
        "calls",
        "logical_blocks",
        "sims",
        "ns",
        "late",
    ):
        assert c[k] == h[k]
