import json
import pytest
from tools.v13 import a3_data as a, a3_runtime as rt


def test_replayed_endings():
    rows = json.loads((a.DOC / "rows.json").read_text())
    for r in rows:
        assert rt.eligible(r["lane"], r["moves"]) == ("exact_nodes" in r)
        if not r["strict"]:
            continue
        best, gain = rt.resolve(r["chosen"], r["visits"], r["bounds"])
        assert best == r["corrected"] and gain > 0
        assert rt.resolve(best, r["visits"], r["bounds"]) == (best, 0)


def test_hold_ties_and_decline_unknown():
    assert rt.resolve(1, [[0, 1]], [[0, 1, 1], [1, 1, 1]]) == (1, 0)
    with pytest.raises(ValueError):
        rt.resolve(0, [], [[0, -1, 1]])
    with pytest.raises(ValueError):
        rt.resolve(2, [], [[0, 1, 1]])
    assert not rt.eligible("chess", [])
    assert not rt.eligible("othello6", [36] * 24)
    assert not rt.eligible("hex5", list(range(16)))


def test_gpu_cells():
    data = json.loads((a.DOC / "GPU.json").read_text())
    assert len(data["cells"]) == 108
    assert all(
        r["exact"] and r["max_abs"] == 0 and r["baseline"]["n"] == r["fast"]["n"] == 24
        for r in data["cells"]
    )
    for name in ("baseline", "fast"):
        assert data[name] == sum(r[name]["sum"] for r in data["cells"])
