"""Negative controls for the serial A3 accounting witness. No accelerator needed."""

from copy import deepcopy
import pytest

from tools.v13.a3_ledger import compare, reconcile
from tools.v13.a3_ledger_build import inject


def sample():
    events = [
        dict(kind="plan", requested=3, miss=0),
        dict(kind="plan", requested=3, miss=2),
    ]
    key = dict(epoch=1, seq=4, hash=3, rows=2, deadline=100)
    events.extend([dict(key, kind="sent"), dict(kind="commit", seq=4)])
    wire = [dict(key, evaluated=2, expired=False, done_ns=55, payload="a" * 64)]
    return dict(a3=events, gpu_blocks=2, blocks=4, late_dropped=0), wire


def test_ledger_partial_and_full_cache():
    r, w = sample()
    c = reconcile(r, w)["counts"]
    assert c["requested"] == c["saved"] + c["wire_rows"] == 6
    assert c["requested"] > c["saved"] == 4
    assert c["evaluated"] == c["committed_rows"] == 2
    assert c["logical"] == 2 and c["cache"] == c["sent"] == 1


@pytest.mark.parametrize("expired", [True, False])
def test_ledger_dispatch_vs_expiry(expired):
    r, w = sample()
    r["a3"].pop()
    r.update(gpu_blocks=1, late_dropped=1)
    w[0].update(evaluated=0 if expired else 2, expired=expired, done_ns=101)
    c = reconcile(r, w)["counts"]
    assert (
        c["logical"]
        == c["cache"]
        == c["sent"]
        == c["expired" if expired else "late"]
        == 1
    )
    assert c["committed_rows"] == 0
    assert c["evaluated"] == (0 if expired else 2)


@pytest.mark.parametrize(
    "key", ["epoch", "hash", "seq", "rows", "deadline", "evaluated"]
)
def test_ledger_wrong_wire(key):
    r, w = sample()
    w[0][key] += 1
    with pytest.raises(ValueError):
        reconcile(r, w)


@pytest.mark.parametrize(
    "mutation",
    [
        "stale",
        "duplicate",
        "missing",
        "extra",
        "unplanned",
        "unpaid",
        "logical",
        "false_drop",
        "bool",
        "expired",
    ],
)
def test_ledger_bad_witness(mutation):
    r, w = sample()
    if mutation == "stale":
        w[0]["done_ns"] = 100
    if mutation == "duplicate":
        r["a3"].extend(r["a3"][1:])
        w.append(w[0])
        r["gpu_blocks"] += 1
    if mutation == "missing":
        w.clear()
    if mutation == "extra":
        w.append(w[0])
    if mutation == "unplanned":
        r["a3"].pop(1)
    if mutation == "unpaid":
        r["a3"].pop(2)
    if mutation == "logical":
        r["gpu_blocks"] = 1
    if mutation == "false_drop":
        r["a3"].pop()
        r.update(late_dropped=1, gpu_blocks=1)
    if mutation == "bool":
        w[0]["epoch"] = True
    if mutation == "expired":
        w[0].update(expired=True, evaluated=0)
    with pytest.raises(ValueError):
        reconcile(r, w)


@pytest.mark.parametrize("field", ["graph", "decision", "ledger"])
def test_ledger_first_divergence(field):
    a = dict(
        graph=[dict(block=1, sha=[1]), dict(block=2, sha=[5])],
        decision={"visits": [1.0]},
        ledger=[],
    )
    b = deepcopy(a)
    compare(a, b)
    if field == "graph":
        b[field][-1]["sha"] = [4]
    if field == "ledger":
        b[field].append(dict())
    if field == "decision":
        b[field]["visits"] = [0.9, 0.1]
    with pytest.raises(ValueError, match="block 2" if field == "graph" else None):
        compare(a, b)


def test_ledger_build_refuses_ambiguous_edits():
    assert inject("abc", "b", "-") == "a-c"
    for s in ["abc", "abb"]:
        with pytest.raises(RuntimeError):
            inject(s, "b" if s == "abb" else "d", "e")


def test_ledger_truncated_raw(tmp_path):
    from tools.v13.a3_ledger import audit_trace

    f = tmp_path / "broken.jsonl"
    f.write_text("[]\n")
    with pytest.raises(ValueError, match="incomplete witness"):
        audit_trace(f)


def test_ledger_bad_payload_digest():
    r, w = sample()
    w[0]["payload"] = "00"
    with pytest.raises(ValueError, match="payload"):
        reconcile(r, w)
