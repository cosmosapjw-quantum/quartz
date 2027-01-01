"""Unit tests for the development-only NN work meter. No GPU or RC needed."""

import numpy as np
import pytest

from tools.v13 import dev_equal as eq


class Tier:
    def __init__(self, capacity):
        self.B = capacity

    def run_slice(self, rows, vectorized):
        return (
            np.tile(np.array([0.6, 0.25, 0.75], dtype=np.float32), (len(rows), 1)),
            1,
            2,
        )


class Worker:
    lane_id = n = ch = 1
    L = 2

    def __init__(self):
        self.tiers = [Tier(n) for n in (1, 12, 48)]

    def run_rows(self, rows, vectorized):
        return next(t for t in self.tiers if t.B >= len(rows)).run_slice(
            rows, vectorized
        )


def item(i):
    return dict(player=1, ply=i, n_actions=2, legal=[0, 1], planes=np.array([i]))


def test_prefix_cap_across_two_calls_and_remainder():
    meter = eq.Meter(Worker())
    meter.start(eq.CAPPED)
    meter.run_rows([item(0)])
    values, _, _ = meter.run_rows([item(i) for i in range(1, 13)])
    np.testing.assert_allclose(values[10], [0.6, 0.25, 0.75])
    np.testing.assert_allclose(values[11], [0.0, 0.5, 0.5])
    tail, pack, gpu = meter.run_rows([item(13)])
    np.testing.assert_allclose(tail[0], [0.0, 0.5, 0.5])
    assert pack == gpu == 0
    record = meter.finish([1, 12, 1])
    assert record["real_rows"] == 12 and record["uniform_rows"] == 2
    assert record["graphs"] == [[1, 1], [11, 12]] and record["slots"] == 13
    meter.start(eq.NATIVE)
    meter.run_rows([item(i) for i in range(13)])
    native = meter.finish([13])
    assert (
        native["real_rows"] == 13
        and native["slots"] == 48
        and native["uniform_rows"] == 0
    )
    meter.detach()
    assert all("run_slice" not in vars(tier) for tier in meter.worker.tiers)


def test_wire_mismatch_and_stale_state():
    meter = eq.Meter(Worker())
    with pytest.raises(ValueError, match="unsolicited"):
        meter.run_rows([item(0)])
    meter.start(eq.CAPPED)
    with pytest.raises(ValueError, match="meter state"):
        meter.start(eq.NATIVE)
    meter.run_rows([item(0)])
    with pytest.raises(ValueError, match="dispatch mismatch"):
        meter.finish([2])


def quartet(real, variant):
    return [
        dict(
            model="m",
            lane="hex5",
            j=0,
            slot=i,
            clock="virtual",
            expired=0,
            rtt_ns=1000,
            request={"seed": 1, "moves": []},
            arm=arm,
            response=dict(
                chosen_idx=0,
                visit_probs=[[0, 1.0]],
                root_value=0.0,
                blocks=10,
                late_dropped=0,
                sims_total=160,
            ),
            counter=dict(
                root="same",
                variant=variant,
                real_rows=n,
                graphs=[[n, 12]],
                nn_slices=[["state"] * n],
            ),
        )
        for i, (n, arm) in enumerate(zip(real, eq.dev.schedule(0)))
    ]


@pytest.mark.parametrize(
    "rows,variant,flags",
    [
        ([12] * 4, eq.CAPPED, []),
        ([12, 10, 10, 12], eq.CAPPED, ["under_quota", "unequal_rows"]),
        ([9] * 4, eq.CAPPED, ["under_quota"]),
        ([13] * 4, eq.CAPPED, ["over_quota"]),
        ([9] * 4, eq.NATIVE, []),
        ([13, 12, 12, 13], eq.NATIVE, ["unequal_rows"]),
    ],
)
def test_exact_count(rows, variant, flags):
    assert eq.classify(quartet(rows, variant)) == flags


def test_injected_root_late_and_repeat_error():
    q = quartet([12] * 4, eq.CAPPED)
    q[0]["counter"]["root"] = "wrong"
    q[3]["response"]["late_dropped"] = 1
    assert set(eq.classify(q)) == {"root_mismatch", "unstable", "incomplete"}


def test_deny_partial_summary():
    with pytest.raises(ValueError, match="partial"):
        eq.summarize(quartet([12] * 4, eq.NATIVE))


def test_serial_singletons_keep_native_and_refuse_padding():
    from tools.v13.dev_equal_serial import serial_adapter, SerialMeter, check_singletons

    original = eq.Meter
    with serial_adapter():
        assert eq.Meter is SerialMeter
        meter = eq.Meter(Worker())
        meter.start(eq.NATIVE)
        meter.run_rows([item(i) for i in range(12)])
        assert meter.finish([12])["graphs"] == [[12, 12]]
        meter.start(eq.CAPPED)
        values, p, g = meter.run_rows([item(i) for i in range(13)])
        np.testing.assert_allclose(values[-1], [0, 0.5, 0.5])
        assert (p, g) == (12, 24)
        record = meter.finish([13])
        assert record["uniform_rows"] == 1 and record["slots"] == 12
        check_singletons([dict(counter=record)])
        record["graphs"] = [[12, 12]]
        with pytest.raises(ValueError, match="tier or row"):
            check_singletons([dict(counter=record)])
        meter.detach()
    assert eq.Meter is original


def test_serial_adapter_restores_after_failure():
    from tools.v13.dev_equal_serial import serial_adapter

    original = eq.Meter
    with pytest.raises(RuntimeError):
        with serial_adapter():
            raise RuntimeError()
    assert eq.Meter is original


def test_serial_launcher_signature_and_incomplete(tmp_path, monkeypatch):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from tools.v13 import dev_equal_serial as serial

    monkeypatch.setattr(eq, "TARGET", tmp_path)
    monkeypatch.setattr(eq.dev, "BIN", tmp_path / "fake-bin")
    eq.dev.BIN.write_text("fake")
    monkeypatch.setattr(eq.dev, "BINARY", eq.dev.digest(eq.dev.BIN))
    monkeypatch.setattr(eq.dev, "lease", nullcontext)
    monkeypatch.setattr(eq.dev, "load_assets", lambda: {})
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fake")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))

    def fail_collect(raw, inventory):
        assert raw.name == "rows.jsonl" and not inventory
        raise RuntimeError("test interruption")

    monkeypatch.setattr(eq, "collect", fail_collect)
    with pytest.raises(RuntimeError, match="test interruption"):
        serial.main()
    result = json.loads(next(tmp_path.rglob("dev_summary.json")).read_text())
    assert result["status"] == "INCOMPLETE" and result["failure"] == "RuntimeError"
