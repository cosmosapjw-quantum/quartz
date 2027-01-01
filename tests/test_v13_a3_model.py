import json
from tools.v13 import a3_data as a, a3_model as m
from tools.v13.dev_replay import digest, fingerprint


def test_match():
    data = json.loads((a.DOC / "MODEL.json").read_text())
    assert data["source"] == digest(a.Path(m.__file__))
    assert data["panel"] == m.PANEL == digest(a.DOC / "rows.json")
    assert data["rows"] == 3187 and len(data["fits"]) == 9
    assert len({r["checkpoint"] for r in data["fits"]}) == 9
    assert len(set(data["loss_hashes"].values())) == 3
    for s in m.SEEDS:
        group = [r for r in data["fits"] if r["seed"] == s]
        assert {r["treatment"] for r in group} == set(m.MODES)
        assert len({(r["initial"], r["order"]) for r in group}) == 1
        assert all(r["steps"] == 270 and r["verified_reload"] for r in group)
        assert all(r["loss_hash"] == data["loss_hashes"][r["treatment"]] for r in group)


def test_targets_independent_of_training():
    frozen = json.loads((a.DOC / "rows.json").read_text())
    ev = {r["orbit"]: r for r in frozen if r["role"] == "eval"}
    assert len(ev) == 47 and fingerprint(frozen) == m.PANEL
    for r in json.loads((a.DOC / "MODEL.json").read_text())["fits"]:
        z = r["challenge"]
        assert {p["orbit"] for p in z["points"]} == set(ev)
        strong = [p for p in z["points"] if ev[p["orbit"]]["strict"]]
        assert len(strong) == 9
        assert (
            sum(p["action"] == ev[p["orbit"]]["corrected"] for p in strong) == z["hits"]
        )
        assert sum(p["unique"] and p["hit"] for p in strong) == z["unique"]
