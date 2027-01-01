import gzip
import json
import pytest
from tools.v13.a6_proof import DOC, mates, digest
from tools.v13 import a6_proof as p
from pathlib import Path
import hashlib


def test_all_mate_witnesses():
    chess = pytest.importorskip("chess")
    meta = json.loads((DOC / "PROOF.json").read_text())
    assert meta["source"] == digest(Path(p.__file__))
    raw = gzip.decompress((DOC / "witness.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == meta["witness"]
    seen = set()
    for role, items in json.loads(raw).items():
        moves = targets = 0
        for item in items:
            board = chess.Board()
            for mv in item["moves"]:
                assert not board.is_game_over()
                board.push_uci(mv)
            assert not board.is_game_over()
            assert board.epd() == item["position"] and board.epd() not in seen
            seen.add(board.epd())
            before = board.fen()
            assert mates(board) == item["mate"] and item["mate"]
            assert board.fen() == before
            moves += board.legal_moves.count()
            targets += len(item["mate"])
        r = meta["parts"][role]
        assert (len(items), moves, targets) == (r["roots"], r["actions"], r["mates"])


def test_game_independent_mass_bound():
    from itertools import product
    from fractions import Fraction as F

    for q in product([-1, 0, 1], repeat=4):
        m = [i for i, v in enumerate(q) if v == 1]
        if m:
            pi = [F(i, 10) for i in range(1, 5)]
            gain = F(sum(q[i] for i in m), len(m)) - sum(a * v for a, v in zip(pi, q))
            assert gain == sum(a * (1 - v) for a, v in zip(pi, q) if v != 1) >= 0
