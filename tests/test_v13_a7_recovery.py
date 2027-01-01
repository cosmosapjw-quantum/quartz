import pytest
from tools.v13 import a7_recovery as rec


def test_recover_times(tmp_path):
    p = tmp_path / "summary.json"
    data = dict(
        panel={"score": 0.25},
        fit=dict(time=1, train_seconds=2, eval_seconds=3, losses=[0.5]),
    )
    rec.publish(p, data)
    second = dict(data, fit=dict(data["fit"], time=42))
    rec.publish(p, second)
    assert rec.read(p) == data
    for update in (
        dict(panel={}),
        dict(fit=dict(data["fit"], losses=[1])),
        dict(fit=dict(data["fit"], time=-1)),
    ):
        with pytest.raises(ValueError):
            rec.publish(p, dict(data, **update))


def test_no_if_ledger_changed(tmp_path):
    p = tmp_path / "ledger.json"
    rec.publish(p, dict(time=1))
    with pytest.raises(ValueError):
        rec.publish(p, dict(time=2))
