import json
from pathlib import Path
import copy
import socket
from concurrent.futures import Future
import pytest
from tools.v13 import jan_stream as s, jan_stream_audit as a


def sample():
    n = 130
    out = []
    for i in range(n):
        for h in range(6):
            out.append(dict(lane="x", i=i, kind=s.M[(i + h) % 6]))
    for i in range(n):
        out.append(
            dict(
                lane="x",
                i=i,
                kind="short",
                actual={
                    "blocks": 2 if i >= 2 else 1,
                    "sims_total": 32 if i >= 2 else 16,
                },
            )
        )
        if i >= 2:
            out.append(dict(lane="x", i=i, kind="long"))
    return out


@pytest.mark.parametrize(
    "kind", ["absence", "order", "duplicate", "early", "reveal", "foreign"]
)
def test_stream_fault(kind):
    rows = sample()
    assert len(a.index(rows, "x", 130)[1]) == 128
    r = copy.deepcopy(rows)
    if kind == "absence":
        r.pop()
    if kind == "order":
        r[0], r[1] = r[1], r[0]
    if kind == "duplicate":
        r.append(r[-1])
    if kind == "early":
        r[780]["actual"].update(blocks=2, sims_total=32)
    if kind == "reveal":
        r[130], r[-1] = r[-1], r[130]
    if kind == "foreign":
        r[2]["lane"] = "y"
    with pytest.raises(ValueError):
        a.index(r, "x", 130)


def test_early_reply_and_socket(tmp_path):
    path = str(tmp_path / "p")
    with socket.socket(socket.AF_UNIX) as sock:
        s.o.bind_serial(sock, path)
        x = Future()
        x.set_result(None)
        assert s.wait_channel(sock, x) is None
        with socket.socket(socket.AF_UNIX) as client:
            client.connect(path)
            with s.wait_channel(sock, Future()) as channel:
                channel.sendall(b"0")
                assert client.recv(1) == b"0"


def test_gameless():
    import numpy as np

    p = s.a.Likelihood(
        128,
        json.loads((Path(s.j.__file__).with_name("jan_ttt.json")).read_text())["rows"],
    )
    p.update(np.linspace(0.01, 0.9, 28), True)
    assert p.bank.n == 1 and abs(p.bank.w.sum() - 1) < 1e-12
    assert np.isclose(p.bank.w[0] / p.bank.w[-1], 0.01 / 0.9)
