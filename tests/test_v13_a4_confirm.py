"""Small, public-only regression and adversarial samples for the independent solver."""

import json
import pytest
from tools.v13 import a4_confirm as c


def panel():
    return json.loads((c.DOC / "rows.json").read_text())


def test_archive_and_orbits():
    published = json.loads((c.DOC / "CONFIRM.json").read_text())
    rows = panel()
    assert c.fingerprint(rows) == published["panel"]
    assert c.digest(c.Path(c.__file__)) == published["source"]
    assert c.digest(c.Path(c.grid.__file__)) == published["grid"]
    assert published["archive"]["eligible"] == len(rows)
    assert published["archive"]["groups"] == 480
    assert published["archive"]["unique_raw"] == 2702
    assert published["archive"]["chosen_mismatch"] == 0
    assert published["selected"]["unique_raw"] == 428
    assert published["selected"]["chosen_mismatch"] == 0
    assert published["selected"]["cross_role_boards"] == 0
    assert published["selected"]["cross_group_orbits"] == 0
    # Limit CI to a stratified sample. Full replay is run separately on the workstation.
    cells = {}
    for r in rows:
        key = (r["lane"], r["role"], r["strict"])
        cells.setdefault(key, r)
    summary, _ = c.audit(list(cells.values()))
    assert summary["strict"] == sum(k[-1] for k in cells)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("gid", -1, "split"),
        ("orbit", "forged", "feature orbit"),
        ("bounds", [], "action values"),
        ("player", True, "side"),
        ("visits", [[1, 1], [1, 0]], "bad visits"),
        ("chosen", True, "action"),
        ("gain", "0", "target mismatch"),
        ("strict", False, "target mismatch"),
        ("survivors", 0, "value label"),
    ],
)
def test_reject_mutation(field, value, error):
    r = next(r for r in panel() if r["strict"])
    with pytest.raises(ValueError, match=error):
        c.audit([dict(r, **{field: value})])


def test_reject_duplicate():
    row = panel()[0]
    with pytest.raises(ValueError, match="duplicate orbit"):
        c.audit([row, row])


def test_sibling_completeness():
    k = "othello6"
    moves = []
    board = c.grid.start(k)
    who = 1
    while board.count(0) > 8:
        a, board = next(iter(c.grid.options(k, board, who).items()))
        moves.append(a)
        who = 3 - who
    children = [
        dict(moves=moves + [i])
        for i, b in c.grid.options(k, board, who).items()
        if c.grid.options(k, b, 3 - who)
    ]
    rows = [dict(moves=moves), *children]
    assert children and len(c.family(k, rows)) == len(rows)
    with pytest.raises(ValueError, match="sibling coverage"):
        c.family(k, rows[:-1])


def test_legal_symmetries():
    assert {k: len({tuple(p) for p in c.perms(k)}) for k in c.grid.SIZE} == dict(
        othello6=8, othello8=8, gravity_connect4=2, hex5=2, gomoku7=8
    )

    def keys(m):
        b, w = c.grid.recover("gomoku7", m)
        return c.orbits("gomoku7", m, b, w, c.grid.options("gomoku7", b, w))

    a, b = keys([0, 2, 8, 19]), keys([8, 2, 0, 19])
    assert a[1] == b[1] and a[0] != b[0]
