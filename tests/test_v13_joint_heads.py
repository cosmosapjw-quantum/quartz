import pytest
from tools.v13 import joint_heads as h


def test_project():
    for z in (-1, 0, 1):
        for lo in (-1, 0, 1):
            for u in range(lo, 2):
                y = h.project(z, [[0, lo, u]])
                assert lo <= y <= u
                for v in range(lo, u + 1):
                    assert (y - v) ** 2 + (z - y) ** 2 <= (z - v) ** 2
    assert h.project(-1, [[0, -1, -1], [1, 1, 1]]) == 1
    for b in ([], [[0, 1, -1]], [[0, -1, 1], [0, 1, 1]]):
        with pytest.raises(ValueError):
            h.project(0, b)


def test_factor():
    assert h.effect(dict(OO=1, CO=2, OC=4, CC=8)) == dict(
        policy=2.5, value=4.5, interaction=3, joint=7
    )
    with pytest.raises(ValueError):
        h.effect(dict(OO=0, OC=3, CC=4))


def test_actual_training_support():
    import json
    from pathlib import Path
    from tools.v13 import joint_heads_play as a, joint_heads_audit as audit
    from tools.v13.dev_replay import digest

    root = Path(__file__).resolve().parents[1] / "docs/research/quartz-joint-20270101"
    assert digest(root / "HEADS_PROTOCOL.txt") == h.PROTOCOL
    assert digest(root / "HEADS_TRAIN.json") == a.PIN
    train = json.loads((root / "HEADS_TRAIN.json").read_text())
    assert train["projected"] == {
        "hex5": 1,
        "gomoku7": 1,
        "gravity_connect4": 0,
        "othello6": 0,
        "othello8": 0,
    }
    assert train["effects"] == h.contrast(train["fits"])
    assert len({fit["loss_hash"] for fit in train["fits"]}) == 4
    assert train["source"] == digest(Path(h.__file__))
    assert train["plan"] == h.PROTOCOL
    assert train["heldout"]["kept"] == 1280 and not train["heldout"]["train"]
    train["fits"][0]["order"] = "wrong"
    with pytest.raises(ValueError):
        h.contrast(train["fits"])
    with pytest.raises(ValueError):
        audit.prove("hex5", {"target": 1, "z": -1, "moves": [0], "player": 1})


def test_complete_arena():
    import json
    from pathlib import Path
    from tools.v13 import joint_heads_play as a, joint_heads_replay as b
    from tools.v13.dev_replay import digest

    root = Path(__file__).resolve().parents[1] / "docs/research/quartz-joint-20270101"
    result = json.loads((root / "HEADS_PLAY.json").read_text())
    assert result["runner"] == digest(Path(a.__file__)) and result["audit"] == digest(
        Path(b.__file__)
    )
    assert result["prior"] == a.PIN
    assert len(a.schedule()) == len(set(a.schedule())) == result["raw_pairs"] == 108
    assert result["games"] == 216 and result["overlap"] == 0
    assert result["effects"] == b.contrast(result["summary"])
    assert result["null_pairs"] == 27
    assert (
        len(
            {
                x["opening_hash"]
                for lane in result["design"]["ops"].values()
                for x in lane
            }
        )
        == 9
    )
    assert result["effects"]["all"]["joint"][0] == pytest.approx(1 / 84)
    with pytest.raises(ValueError):
        b.analyze([])
    with pytest.raises(ValueError):
        a.search_seed("gomoku7", 1)


def test_repeated_training_evidence():
    import json
    from pathlib import Path
    from tools.v13 import joint_heads_summary as s, joint_heads_repeat as rp
    from tools.v13.dev_replay import digest

    p = Path(__file__).resolve().parents[1] / "docs/research/quartz-joint-20270101"
    r = json.loads((p / "HEADS_REPEAT.json").read_text())
    x = json.loads((p / "HEADS_AUDIT.json").read_text())
    assert x["repeat"] == digest(p / "HEADS_REPEAT.json") and x["source"] == digest(
        Path(s.__file__)
    )
    assert r["source"] == digest(Path(rp.__file__)) and len(r["checks"]) == 12
    assert all(row["equal"] and row["equal_scores"] for row in r["checks"])
    assert not any(row["equal_original"] for row in r["checks"])
    for i, k in enumerate(("fit", "repeat1", "repeat2")):
        rec = x["runs"][k]
        assert rec["stats"]["raw"] == r["inputs"][i]
        assert rec["omit"] == s.leave_out(rec["stats"]["summary"])
    assert (
        r["effects"] == r["repeat_effects"] == x["runs"]["repeat1"]["stats"]["effects"]
    )
    assert (
        r["effects"]["average"]["regret"]["joint"]
        < 0
        < x["runs"]["repeat1"]["omit"]["connect4"]
    )
