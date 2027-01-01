"""LE consumer contract, no legacy row required for training."""

from checkpoint150 import *
from metrics150 import check140


def trace(q):
    return [
        q[k]
        for k in (
            "best_debug",
            "evals",
            "visits",
            "counts",
            "q_est",
            "empirical",
            "empirical_value",
            "legal_debug",
            "certificate",
            "stop",
        )
    ]


def lean(d, l):
    check140(d)
    check140(l)
    assert (
        trace(d) == trace(l)
        and d["facts"] == l["facts"]
        and d["bounds"] == l["bounds"]
        and d["expansion145"] == l["expansion145"]
    )
    assert (
        d["encoded_bytes"] == l["encoded_bytes"]
        and l["schema150"] == "lean_expansion_v1"
        and l["interior144"] is None
    )
    s = l["legacy_summary150"]
    assert (
        l["legacy_count150"]
        == s["count"]
        == len(d["interior144"]["rows"])
        == l["expansion145"]["legacy_visited"]
    )
    assert {k: v for k, v in s.items() if k != "count"} == {
        k: v for k, v in d["interior144"].items() if k != "rows"
    }


def rowcheck(r):
    ts = r["teachers143"]
    assert set(ts) == {"B", "DV", "LE"} and ts["B"] == r["B"]
    check140(ts["B"])
    lean(ts["DV"], ts["LE"])
    assert (
        trace(ts["B"]) == trace(ts["LE"])
        and r["legal"] == ts["B"]["legal"]
        and r["legal_debug"] == ts["B"]["legal_debug"]
    )
    assert ts["LE"]["paid"]["nodes"] == 0 and len(r["x"]) == 256
    if r["reference"] is not None:
        check140(r["reference"])
        assert r["reference"]["legal_debug"] == r["legal_debug"]
    if r["pairs143"]:
        assert (
            len(r["pairs143"]) == 2
            and r["pairs143"][0]["order"] == r["pairs143"][1]["order"][::-1]
        )
        for p in r["pairs143"]:
            lean(p["arms"]["DV"], p["arms"]["LE"])
            assert (
                trace(p["arms"]["LE"]) == trace(ts["LE"])
                and p["arms"]["LE"]["expansion145"] == ts["LE"]["expansion145"]
            )
