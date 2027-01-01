from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.v13 import a4_fault as f
from tools.v13.alpha_runtime import request


@pytest.fixture
def root(monkeypatch):
    monkeypatch.setattr(f, "monotonic_ns", lambda: 20_000_000)
    srv = SimpleNamespace(poisoned=False, seq=0, proc=Mock(), _buf=bytearray())
    req = request("chess", ["e2e4"], True, "off", 8200000, False)
    return srv, req, {3532: "a7a6", 3533: "a7a5"}


@pytest.mark.parametrize(
    "keys,choice",
    [([], None), ([1, 1], None), ([1], True), ([True], None), ([1], 2), ([-1], None)],
)
def test_bad_fallback(root, keys, choice):
    srv, q, _ = root
    with pytest.raises(ValueError):
        f.guarded(srv, q, keys, fallback=choice)
    assert srv.seq == 0


def test_good_response(root, monkeypatch):
    srv, q, leg = root
    reply = dict(
        chosen_idx=3533, move_str="a7a5", evaluator_loaded=True, evaluator_sha256="sha"
    )
    ex = Mock(return_value=reply)
    monkeypatch.setattr(f, "_exchange", ex)
    z = f.guarded(srv, q, leg, expected_evaluator="sha")
    assert z["response"] is reply and z["action"] == 3533 and z["seq"] == 1
    assert z["submitted"] and not z["restart"] and not z["fallback"]
    assert ex.call_args.args[2] == 28_000_000 - f.MIN_WAIT_NS
    srv.proc.kill.assert_not_called()


@pytest.mark.parametrize(
    "fail,why",
    [
        (TimeoutError(), "timeout"),
        (BrokenPipeError(), "transport"),
        (f.ServerProtocolError(), "transport"),
        (None, "engine"),
        ({"error": "gpu QZ173 correlation mismatch"}, "correlation"),
        ({"chosen_idx": True}, "illegal"),
        ({"chosen_idx": 1}, "illegal"),
        ({"chosen_idx": 3533, "move_str": "a7a6"}, "encoding"),
        (
            {
                "chosen_idx": 3533,
                "move_str": "a7a5",
                "evaluator_loaded": True,
                "evaluator_sha256": "different",
            },
            "evaluator",
        ),
    ],
)
def test_abandon_and_forbid_reuse(root, monkeypatch, fail, why):
    srv, q, legal = root
    event = (
        Mock(side_effect=fail)
        if isinstance(fail, Exception)
        else Mock(return_value=fail)
    )
    monkeypatch.setattr(f, "_exchange", event)
    z = f.guarded(srv, q, legal, expected_evaluator="sha")
    assert z["reason"] == why and z["action"] == 3532 and z["move_str"] == "a7a6"
    assert z["response"] is None and z["submitted"] and z["fallback"] and z["restart"]
    with pytest.raises(f.ServerProtocolError):
        f.guarded(srv, q, legal)
    event.assert_called_once()
    srv.proc.kill.assert_called_once_with()


def test_late_valid_result_never_credited(root, monkeypatch):
    srv, q, legal = root

    def delay(*args):
        monkeypatch.setattr(f, "monotonic_ns", lambda: 28_000_009)
        return dict(chosen_idx=3532, move_str="a7a6", evaluator_loaded=True)

    monkeypatch.setattr(f, "_exchange", delay)
    z = f.guarded(srv, q, legal, fallback=3533)
    assert (
        z["overdue"]
        and z["response"] is None
        and z["action"] == 3533
        and z["reason"] == "late"
    )


def test_no_budget(root):
    srv, q, legal = root
    z = f.guarded(srv, q, legal, started_ns=11_000_000)
    assert not z["submitted"] and not z["restart"] and srv.seq == 0
    assert z["reason"] == "exhausted" and z["overdue"]


def test_wrong_mode(root):
    srv, q, legal = root
    with pytest.raises(ValueError):
        f.guarded(srv, dict(q, budget_scope="search"), legal)


def test_unexpected_output_without_submission(root):
    srv, q, legal = root
    srv._buf.extend(b"surplus")
    z = f.guarded(srv, q, legal)
    assert z["restart"] and not z["submitted"] and srv.seq == 0
    assert srv.poisoned


def test_probe_rejects_no_legal():
    p = f.LegalProbe.__new__(f.LegalProbe)
    p.client = Mock()
    p.client.send.return_value = {"response": {"lane": "chess", "actions": []}}
    with pytest.raises(ValueError):
        p.read("chess", [])


def test_reconstruct_fault_report():
    from pathlib import Path
    import hashlib
    import json

    root = Path(__file__).resolve().parents[1]
    report = json.loads(
        (root / "docs/research/quartz-alpha4-20270101/FAULT.json").read_text()
    )
    assert report["source"] == hashlib.sha256(Path(f.__file__).read_bytes()).hexdigest()
    assert (
        report["test_source"] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    )
    data = report["raw"]
    assert (
        report["trace"]
        == hashlib.sha256((json.dumps(data, indent=2) + "\n").encode()).hexdigest()
    )
    assert len(data) == 24
    keys = []
    for gen, r in enumerate(data, 1):
        assert gen == r["generation"]
        assert (r["mode"] == "fresh") == (gen % 2 == 0)
        z = r["result"]
        assert 0 <= z["action"] < 49 and z["client_ns"] <= r["observed_ns"]
        assert z["accepted"] == (r["logical"] is not None) == (not z["fallback"])
        if gen % 2:
            assert z["restart"] and z["fallback"] and r["injections"] == [r["mode"]]
        for rx, tx in zip(r["rx"], r["tx"], strict=True):
            assert all(tx[k] == v for k, v in rx.items())
            keys.append((gen, rx["epoch"], rx["seq"]))
    assert len(keys) == len(set(keys)) == report["physical_frames"] == 22
    for name, part in [("faults", data[::2]), ("recovery", data[1::2])]:
        item = report[name]
        assert item["accepted"] == sum(r["result"]["accepted"] for r in part)
        assert item["physical_rows"] == sum(
            w["evaluated"] for r in part for w in r["tx"]
        )
        assert item["accepted_logical_blocks"] == sum(r["logical"] or 0 for r in part)
        assert item["late"] == sum(r["observed_ns"] > 8_000_000 for r in part)
    old, new = report["worker_restart"]
    assert old["worker"] != new["worker"] and old["engine"] != new["engine"]
    assert old["result"]["restart"] and old["logical"] is None and new["warmup"]
