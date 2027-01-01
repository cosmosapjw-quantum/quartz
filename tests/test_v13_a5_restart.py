from hashlib import sha256
import json
from pathlib import Path
from struct import pack

import pytest
from tools.v13 import a5_restart as r


def test_publish_once(tmp_path):
    dest = tmp_path / "snapshot"
    r.install(dest, lambda fp: fp.write(b"old"))
    with pytest.raises(ValueError):
        r.install(dest, lambda fp: fp.write(b"new"))
    assert dest.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [dest]


def test_partial_write_is_not_committed(tmp_path):
    def crash(stream):
        stream.write(b"partial")
        raise OSError("synthetic interruption")

    path = tmp_path / "truncated"
    with pytest.raises(OSError):
        r.install(path, crash)
    assert list(tmp_path.iterdir()) == []


def test_reject_concurrent_publication(tmp_path):
    dest = tmp_path / "committed"

    def writer(fp):
        dest.write_bytes(b"winner")
        fp.write(b"loser")

    with pytest.raises(FileExistsError):
        r.install(dest, writer)
    assert dest.read_bytes() == b"winner"


def test_payload_is_typed_and_signed_zero_is_visible():
    torch = pytest.importorskip("torch")
    v = torch.tensor([0.0])
    f = r.exact(v)
    assert f != r.exact(-v)
    assert f != r.exact(v.double())
    assert f != r.exact(v[:, None])
    assert f == r.exact(v.clone())
    assert r.exact({"a": v, "b": 1}) == r.exact({"b": 1, "a": v})


@pytest.mark.parametrize(
    "fault", ["step", "loss", "order", "duplicate", "length", "prefix", "truth"]
)
def test_corrupt_cursor(fault):
    losses = [float(i) for i in range(18)]
    fit = dict(rows=18, steps=18, losses=losses, order=r.fingerprint(list(range(18))))
    order = list(range(18))
    step = 9
    trace = losses[:9]
    r.check_progress(step, trace, order, fit)
    r.check_progress(18, losses, order, fit)
    if fault == "step":
        step = 10
    if fault == "truth":
        step = True
    if fault == "loss":
        trace[4] += 1e-13
    if fault == "order":
        order.reverse()
    if fault == "duplicate":
        order[0] = order[1]
        fit["order"] = r.fingerprint(order)
    if fault == "length":
        trace.pop()
    if fault == "prefix":
        trace[0] = -0.0
    with pytest.raises(ValueError):
        r.check_progress(step, trace, order, fit)


def test_committed_receipt_matches_pilot():
    doc = Path(__file__).resolve().parents[1] / "docs/research/quartz-alpha5-20270101"
    proof = json.loads((doc / "RESTART.json").read_bytes())
    pilot = (doc / "PILOT.json").read_bytes()
    b = proof["first"]["binding"]
    assert sha256(pilot).hexdigest() == b["pilot"] == r.PILOT
    assert sha256(Path(r.__file__).read_bytes()).hexdigest() == b["source"]
    fit = json.loads(pilot)["fit"]
    assert proof["first"]["pid"] != proof["second_pid"]
    assert proof["first"]["optimizer_slots"] == proof["optimizer_slots"] == 61
    assert set(proof["first"]["components"]) == {
        "step",
        "cpu",
        "cuda",
        "order",
        "model",
        "losses",
        "optimizer",
    }
    assert (proof["step"], proof["steps"]) == (r.MID, 18)
    for key in ("rows", "parent", "order", "inputs"):
        assert b[key] == fit[key]
    assert proof["original_checkpoint"] == fit["child"]
    assert proof["restored_state_matches"] and not proof["eligible_for_release"]
    assert proof["resumed_hash"] == proof["target_hash"]
    assert proof["equal_tensors"] == 67 and proof["elements"] == 1320292
    assert pack("!18d", *proof["losses"]) == pack("!18d", *fit["losses"])


def test_abrupt_exit_mid_write_never_exposes_destination(tmp_path):
    import subprocess
    import sys

    if sys.platform != "linux":
        pytest.skip("Linux filesystem contract")
    target = tmp_path / "committed"
    script = """from tools.v13.a5_restart import install
from pathlib import Path
import os,sys
def interrupted(f):
    f.write(b'partial')
    f.flush()
    os.fsync(f.fileno())
    os._exit(17)
install(Path(sys.argv[1]),interrupted)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(target)],
        cwd=Path(__file__).resolve().parents[1],
        timeout=45,
    )
    assert result.returncode == 17 and not target.exists()
    r.install(target, lambda f: f.write(b"complete"))
    assert target.read_bytes() == b"complete"
