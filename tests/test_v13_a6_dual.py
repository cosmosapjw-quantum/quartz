"""Independent replay of all losing parents, including nonprincipal defenses."""

import json
from tools.v13.a6_proof import DOC, digest
import pytest


def test_universal_response():
    chess = pytest.importorskip("chess")
    file = DOC / "pairs.json"
    d = json.loads((DOC / "DUAL.json").read_text())
    assert d["pairs"] == digest(file)
    seen = set()
    for role, rows in json.loads(file.read_text()).items():
        assert len(rows) == d[role + "_pairs"]
        for x in rows:
            b = chess.Board()
            for move in x["moves"]:
                b.push_uci(move)
            assert b.epd() not in seen and not b.is_game_over()
            seen.add(b.epd())
            moves = [z[0] for z in x["defenses"]]
            assert len(set(moves)) == len(moves) and set(moves) == {
                m.uci() for m in b.legal_moves
            }
            for m, w in x["defenses"]:
                b.push_uci(m)
                assert not b.is_game_over()
                b.push_uci(w)
                assert b.is_checkmate()
                b.pop()
                b.pop()
