import json
from tools.v13.deep_cert import ROOT, panel, d


def test_persistent_wins_audit_is_bound_to_the_candidate():
    r = json.loads((ROOT / "docs/research/quartz-deeper-20261230/p0b.json").read_text())
    assert r["native"]["states"] == len(list(panel())) == 152
    assert r["native"]["pairs"] == 4170696
    assert r["native"]["probe"] == d.digest(ROOT / "tools/v13/deep_cert.rs")
    assert r["native"]["game"] == r["sources"]["src/game.rs"]
    assert r["native"]["rules"] == r["sources"]["src/games/gomoku15.rs"]
    for src, h in r["sources"].items():
        assert d.digest(ROOT / src) == h
    for mode in ("debug", "release"):
        z = r["modes"][mode]
        for key in ("proof", "legacy"):
            counts = z["panel"]["batches"][key]["counts"]
            assert counts["counterwin"] == 8 and counts["forbidden"] == 8
            assert counts["quiet_or_double"] == 16 and counts["defense"] == 128
            assert z["panel"]["binary"] == z[key]["binary"]
            for clock in ("virtual", "wall"):
                assert z[key]["untraced"][clock]["n"] == 50
                assert z[key]["untraced"][clock]["wrong"] == 0
