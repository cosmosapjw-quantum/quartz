import pytest
from tools.v13 import dev_link as m


def examples():
    row = dict(
        t_send_mono_ns=100,
        t_recv_mono_ns=250,
        rtt_ns=150,
        bytes=50,
        move_seq=1,
        sender=[103, 104, 106, 118],
        reads=[[120, 221, 222, 224, 50]],
    )
    event = dict(
        ok=True,
        move_seq=1,
        wire_bytes=50,
        read_ns=116,
        format_ns=[170, 180, 190, 200],
        start_write_ns=215,
        after_write_ns=260,
        after_flush_ns=267,
    )
    return row, event


def test_signed_overlaps_and_partition():
    row, event = examples()
    stages = m.split(row, event)
    assert stages["sender_tail"] == -2
    assert stages["wait_return"] == 6
    assert stages["copy_line"] == 26
    assert sum(stages.values()) == 150
    assert (
        m.split(
            dict(row, reads=[[217, 221, 222, 224, 30], [226, 230, 231, 232, 20]]), event
        )["wait_return"]
        == 4
    )


@pytest.mark.parametrize("field", ["reversed", "gap", "size", "empty", "sequence"])
def test_invalid(field):
    row, e = examples()
    if field == "reversed":
        row["reads"][0][1] = 220
        row["reads"][0][2] = 216
    elif field == "gap":
        row["rtt_ns"] += 1
    elif field == "size":
        row["reads"][0][-1] = 12
    elif field == "empty":
        row["reads"] = []
    else:
        e["move_seq"] = 2
    with pytest.raises(ValueError):
        m.split(row, e)


def test_conservation():
    z = m.bound(
        [
            dict(
                rtt_ns=8_800_000,
                parts=dict(write=1_100_000, flush=200_000, client_tail=-1_000_000),
            ),
            dict(
                rtt_ns=8_100_000,
                parts=dict(write=190_000, flush=0, client_tail=-90_000),
            ),
        ]
    )
    assert (
        z["late"] == 2
        and z["potentially_avoidable"] == 1
        and z["irreducible_for_suffix"] == 1
    )


def test_exact_simple_regret():
    assert m.ttt_regret([], 4) == 0
    assert m.ttt_regret([4], 1) == 1
    assert m.ttt_regret([4], 0) == 0
    assert m.ttt_regret([0, 3, 1, 4], 2) == 0
    assert m.ttt_regret([0, 3, 1, 4], 8) == 2
    with pytest.raises(ValueError):
        m.ttt_regret([4], 4)
    with pytest.raises(ValueError):
        m.ttt_regret([0, 3, 1, 4, 2], 8)


def test_empty_stratum_does_not_imply_zero_cost():
    assert m.compare([])["work_proxy_matched"]["delta_right_minus_left_ns"] is None
    with pytest.raises(ValueError):
        m.bound([dict(rtt_ns=1, parts=dict(write=2, flush=0, client_tail=0))])


def test_frozen_oracle_rejects_wrong_player():
    from tools.v13.dev_link_exact import solve

    with pytest.raises(ValueError, match="turn"):
        solve(lambda h: dict(player=-1))
