from pathlib import Path
import json
from tools.v13 import a4_model as m


def test_training_order_and_parent():
    r = json.loads((m.a.DOC / "MODEL.json").read_text())
    base = json.loads((m.a.prev.DOC / "MODEL.json").read_text())
    assert r["source"] == m.digest(Path(m.__file__))
    assert r["panel"] == m.metadata()["panel"]
    assert r["rows"] == base["rows"] + 334 == 3521
    assert (
        r["inputs"] == json.loads((m.a.prev.DOC / "RESCORE.json").read_text())["inputs"]
    )
    assert r["heldout"] == base["heldout"]
    assert len(r["fits"]) == 9
    for seed in m.SEEDS:
        group = [z for z in r["fits"] if z["seed"] == seed]
        assert {z["treatment"] for z in group} == set(m.MODES)
        assert {z["initial"] for z in group} == {
            z["initial"] for z in base["fits"] if z["seed"] == seed
        }
        assert len({z["order"] for z in group}) == 1
        assert all(z["verified_reload"] and z["steps"] == 295 for z in group)


def test_gradient_support():
    rows = json.loads((m.a.DOC / "rows.json").read_text())
    r = json.loads((m.a.DOC / "MODEL.json").read_text())
    for k in m.a.LANES:
        train = [
            (x, m.a.prev.targets(x["visits"], x["bounds"])[0])
            for x in rows
            if x["role"] == "train" and x["lane"] == k
        ]
        assert m.gradient(train) == r["grad"][k]
