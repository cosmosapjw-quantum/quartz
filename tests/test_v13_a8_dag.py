"""Verify chained A7 and A8 DAGs, receipts, and Stockfish-1000 campaign."""

from tools.v13 import a7_review, a8_review


def test_a7_and_a8_replay():
    r7 = a7_review.verify()
    assert r7["prior"] == 165 and r7["proof_epd"] == 384
    r8 = a8_review.verify()
    assert r8["a7_verified"] is True
    assert r8["release"] == "HOLD"
