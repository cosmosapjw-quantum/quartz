import json
from tools.v13.deep_cert import ROOT, panel, d
from tools.v13.a6_migration import historical_path


def test_persistent_wins_audit_is_bound_to_the_candidate():
    r = json.loads((ROOT / "docs/research/quartz-deeper-20261230/p0b.json").read_text())
    assert r["native"]["states"] == len(list(panel())) == 152
    assert r["native"]["pairs"] == 4170696
    assert r["native"]["probe"] == d.digest(ROOT / "tools/v13/deep_cert.rs")
    assert r["native"]["game"] == r["sources"]["src/game.rs"]
    assert r["native"]["rules"] == r["sources"]["src/games/gomoku15.rs"]
    folder = ROOT / "docs/research/quartz-deeper-20261230"
    path = folder / "p0fix.json"
    assert (
        d.digest(path)
        == "573643c97e7016358bc76f7e8bbb0fbc771d4bd0e2068c53b3f9babb3f93860a"
    )
    report = json.loads(path.read_text())
    assert report["base"] == "b0c0e46f0b09188222a7cd0642c61dcdc4dcc2d2"
    assert (
        report["p0b"]
        == d.digest(folder / "p0b.json")
        == "e34d23e074490b0cede095703d27b284dc288e2fb5790a752616be349c1e9f70"
    )
    assert report["before"] == r["sources"]
    assert set(report["after"]) == set(report["before"])
    assert {
        src for src, h in report["after"].items() if report["before"][src] != h
    } == {"src/mcts/coevol166.rs", "src/mcts_server.rs"}
    for src, h in report["after"].items():
        assert d.digest(historical_path(ROOT / src)) == h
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


def test_null_policy_is_only_admitted_for_opted_in_move_requests():
    z = json.loads(
        (ROOT / "docs/research/quartz-deeper-20261230/p0fix.json").read_text()
    )
    assert z["probe"] == d.digest(ROOT / "tools/v13/deep_scope.py")
    assert not z["eligible_for_release"] and not z["eligible_for_confirmation"]
    for cmd in ("move", "search", "cli"):
        assert z["control"]["cases"]["1"][cmd] == dict(n=15, no_value=15)
        for mode in ("debug", "release"):
            run = z["runs"][mode]
            assert run["cases"]["0"][cmd] == dict(n=15, no_value=0)
            assert run["cases"]["1"][cmd] == dict(
                n=15, no_value=15 if cmd == "move" else 0
            )
            assert (
                run["binary"]
                == run["panel"]["binary"]
                == run["timing"]["binary"]
                == run["proof"]["binary"]
            )
            assert run["selfplay"]["rows"] > 0
            for key in ("timing", "proof"):
                for clock in ("virtual", "wall"):
                    sample = run[key]["by_clock"][clock]
                    assert sample["n"] == 50 and sample["wrong"] == 0
