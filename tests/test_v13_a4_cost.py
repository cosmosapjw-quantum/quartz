"""Proof reuse is a property of an entire validated history and one solver."""

from contextlib import ExitStack
from io import StringIO
from pathlib import Path
import json
import shutil
import subprocess
import sys
import pytest
from tools.v13 import a4_cost as c

LANE = "gravity_connect4"
MOVES = [
    2,
    1,
    3,
    4,
    4,
    4,
    4,
    1,
    2,
    3,
    2,
    2,
    1,
    3,
    3,
    5,
    2,
    2,
    0,
    1,
    6,
    6,
    6,
    6,
    6,
    4,
    1,
    4,
    3,
    3,
    1,
    5,
    6,
    5,
    5,
]
FRAME = "[19,[[3,1,1],[1,1,1],[0,-1,-1]]]\n"


class Pipe:
    def __init__(self, frames=FRAME):
        self.stdin = StringIO()
        self.stdout = StringIO(frames)


def test_eligibility_before_lookup():
    cache = c.ProofCache()
    p = Pipe()
    assert cache.before(p, LANE, []) is None
    assert cache.before(p, "go9_cn", [81] * 75) is None
    assert not p.stdin.getvalue()
    cache.before(p, LANE, MOVES)
    with pytest.raises(ValueError):
        cache.before(p, LANE, [2, True] + MOVES[2:])
    assert len(p.stdin.getvalue().splitlines()) == 1


def test_immutable_proof_and_no_phantom_work():
    cache = c.ProofCache()
    p = Pipe()
    moves = MOVES[:]
    first = cache.before(p, LANE, moves)
    assert (
        first["action"] == 1
        and first["exact"]["nodes"] == 19
        and not first["exact"]["cache_hit"]
    )
    moves[0] = 1
    first["exact"]["values"][0][1] = 0
    first["action"] = 3
    hit = cache.before(p, LANE, MOVES)
    assert hit["action"] == 1 and hit["model"] is hit["response"] is None
    assert hit["exact"]["values"] == json.loads(FRAME)[1]
    assert hit["exact"]["cache_hit"] and hit["exact"]["nodes"] == 0
    assert hit["exact"]["source_nodes"] == 19 and hit["client_ns"] > 0
    assert len(p.stdin.getvalue().splitlines()) == 1


def test_solver_change_and_explicit_clear():
    cache = c.ProofCache()
    p, q = Pipe(), Pipe(FRAME * 2)
    cache.before(p, LANE, MOVES)
    assert not cache.before(q, LANE, MOVES)["exact"]["cache_hit"]
    cache.clear()
    assert not cache.before(q, LANE, MOVES)["exact"]["cache_hit"]


def test_hash_collision_and_pass(monkeypatch):
    class AlwaysCollides(tuple):
        def __hash__(self):
            return 1

    key = c._key
    monkeypatch.setattr(c, "_key", lambda *a: AlwaysCollides(key(*a)))
    cache = c.ProofCache()
    p = Pipe(FRAME * 3)
    for seq in (MOVES, MOVES[::-1]):
        assert not cache.before(p, LANE, seq)["exact"]["cache_hit"]
    assert cache.before(p, LANE, MOVES)["exact"]["cache_hit"]
    h = list(range(24))
    p = Pipe("[2,[[36,-1,-1]]]\n" + FRAME)
    assert cache.before(p, "othello6", h)["action"] == 36
    assert not cache.before(p, "othello6", h + [36])["exact"]["cache_hit"]
    assert c._key("othello6", h) != c._key("othello8", h)


def test_bounded_storage():
    cache = c.ProofCache()
    p = Pipe(FRAME * (c.LIMIT + 2))
    for i in range(c.LIMIT + 1):
        moves = [i // 49, (i // 7) % 7, i % 7] + MOVES[3:]
        assert not cache.before(p, LANE, moves)["exact"]["cache_hit"]
    assert not cache.before(p, LANE, [0, 0, 0] + MOVES[3:])["exact"]["cache_hit"]


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "[0,[[0,1,1]]]",
        "[1,[]]",
        "[2,[[1,-1,1]]]",
        "[2,[[1,1,true]]]",
        "[1,[[0,1,1],[0,1,1]]]",
        "[2,[[7,1,1]]]",
        "[2,[[1,2,2]]]",
        "[1,[null]]",
    ],
)
def test_invalid_frames_cannot_be_reused(bad):
    cache = c.ProofCache()
    with pytest.raises(ValueError):
        cache.before(Pipe(bad + "\n"), LANE, MOVES)
    assert not cache.before(Pipe(), LANE, MOVES)["exact"]["cache_hit"]


@pytest.mark.skipif(
    sys.platform != "linux" or not shutil.which("unzip"), reason="Linux ZIP"
)
def test_actual_solver(tmp_path):
    from tools.v13 import a3_package as pkg

    subprocess.run(
        [
            "unzip",
            "-q",
            pkg.ZIP,
            pkg.NAME + "/bin/endings",
            pkg.NAME + "/manifest.json",
            "-d",
            tmp_path,
        ],
        check=True,
    )
    rows = json.loads((pkg.REPORT / "rows.json").read_text())
    cache = c.ProofCache()
    with ExitStack() as stack:
        proc = c.rt.solver(stack, Path(tmp_path) / pkg.NAME)
        count = 0
        for r in rows:
            if not r["strict"]:
                continue
            a = cache.before(proc, r["lane"], r["moves"])
            b = cache.before(proc, r["lane"], r["moves"])
            assert not a["exact"]["cache_hit"] and b["exact"]["cache_hit"]
            assert a["exact"]["values"] == b["exact"]["values"] == r["bounds"]
            assert (
                a["action"]
                == b["action"]
                == min(i for i, v, _ in r["bounds"] if v == a["exact"]["value"])
            )
            count += 1
        assert count == 31


def test_timeout_before_frame_never_publishes():
    class TimedOut:
        def readline(self):
            raise TimeoutError("fault injection")

    cache = c.ProofCache()
    p = Pipe()
    p.stdout = TimedOut()
    with pytest.raises(TimeoutError):
        cache.before(p, LANE, MOVES)
    assert not cache._proofs
    # As in the launcher, replace the failed connection.
    replacement = Pipe()
    assert not cache.before(replacement, LANE, MOVES)["exact"]["cache_hit"]


def test_unproved_bounds_do_not_publish():
    p = Pipe("[20,[[1,-1,1]]]\n")
    cache = c.ProofCache()
    with pytest.raises(ValueError):
        cache.before(p, LANE, MOVES)
    assert not cache._proofs
    with pytest.raises(ValueError):
        cache.before(None, LANE, MOVES)
