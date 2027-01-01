import pytest
from tools.v13.dev_latency import analyze, decompose


def data():
    row = dict(move_seq=3, bytes=80, t_send_mono_ns=10, t_recv_mono_ns=85, rtt_ns=75)
    event = dict(
        move_seq=3,
        wire_bytes=80,
        read_ns=20,
        format_ns=[30, 40, 50, 60],
        start_write_ns=70,
        after_write_ns=80,
        after_flush_ns=90,
        ok=True,
    )
    return row, event


def test_parallel_client_preserves_signed_time():
    row, event = data()
    parts = decompose(row, event)
    assert parts["client_tail"] == -5 and sum(parts.values()) == 75


@pytest.mark.parametrize(
    "bad",
    [
        dict(move_seq=4),
        dict(ok=False),
        dict(read_ns=5),
        dict(wire_bytes=79),
        dict(format_ns=[0, 0, 0, 0]),
        dict(after_flush_ns=75),
    ],
)
def test_reject_misaligned_or_failed_trace(bad):
    r, e = data()
    with pytest.raises(ValueError):
        decompose(r, {**e, **bad})


def test_rtt_closure_and_incomplete():
    r, e = data()
    with pytest.raises(ValueError):
        decompose({**r, "rtt_ns": 74}, e)
    with pytest.raises(ValueError):
        analyze([dict(traced=True)])


def test_crossover_sign():
    parts = decompose(*data())
    rows = [
        dict(traced=b, request={}, rtt_ns=100 + 7 * i + 3 * b, parts=parts)
        for i, b in enumerate([True, False, False, True])
    ]
    assert analyze(rows)["paired_on_minus_off_ns"]["median"] == 3
