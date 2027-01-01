import pytest
from tools.v13 import alpha_cause as c


def test_drop():
    assert c.gravity([0, 1, 0, 1, 0, 1], 0, 1) == 1
    assert c.gravity([0, 1, 0, 1, 0, 1], 2, 2) == -1
    assert c.gravity([1, 0, 1, 0, 1], 1, 2) == 0
    assert c.gravity([1, 0, 1, 0, 1], 5, 2) == -1
    with pytest.raises(ValueError):
        c.gravity([0] * 6, 0, 1)
    with pytest.raises(ValueError):
        c.gravity([0, 1, 0, 1, 0, 1, 0], 3, 2)


@pytest.mark.parametrize(
    "a,b,new,actor,label",
    [
        (3, 3, 4, "PR", "veto"),
        (3, 4, 4, "PR", "proposal"),
        (3, 5, 4, "PR", "mixed"),
        (3, 4, 4, "ref", "opponent"),
    ],
)
def test_origin(a, b, new, actor, label):
    assert c.origin(a, b, new, actor) == label


def test_ref_cannot_override():
    with pytest.raises(ValueError):
        c.origin(2, 3, 4, "ref")


def test_all_changed_endgames():
    # Independent tuple-grid recursion. No bitboards, forced-block pruning,
    # visits or move ordering supplied by the certified policy.
    from functools import lru_cache
    import json

    path = c.p.DOC / "CAUSE.json"
    records = json.loads(path.read_text())["records"]

    def terminal(columns, x):
        y = len(columns[x]) - 1
        who = columns[x][y]
        for u, v in ((1, 1), (1, -1), (0, 1), (1, 0)):
            for off in range(-3, 1):
                if all(
                    0 <= x + t * u < 7
                    and 0 <= y + t * v < len(columns[x + t * u])
                    and columns[x + t * u][y + t * v] == who
                    for t in range(off, off + 4)
                ):
                    return True
        return False

    @lru_cache(maxsize=131072)
    def solve(board, turn):
        best = -1
        available = False
        for a, col in enumerate(board):
            if len(col) == 6:
                continue
            available = True
            child = board[:a] + (col + (turn,),) + board[a + 1 :]
            if terminal(child, a):
                return 1
            best = max(best, -solve(child, -turn))
            if best == 1:
                return 1
        return best if available else 0

    histories = set()
    for g in records:
        if g["lane"] != c.C4:
            continue
        for changes in g["edits"].values():
            for ply, x in changes.items():
                h = x["history"]
                assert len(h) == int(ply)
                histories.add(tuple(h))
                board = tuple(
                    tuple((-1) ** i for i, a in enumerate(h) if a == col)
                    for col in range(7)
                )
                assert {int(i) for i in x["all_values"]} == {
                    j for j, b in enumerate(board) if len(b) < 6
                }
                assert set(x["all_values"].values()) == {-1}
                assert solve(board, (-1) ** len(h)) == -1
    assert len(histories) == 5
