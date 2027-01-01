"""Faults around durable receipts, replay progress and the opponent cutoff."""

import json
import sys

import pytest

from tools.v13 import a6_state as j

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="Linux flock and directory fsync"
)


@pytest.fixture
def pair(tmp_path):
    return tmp_path / "primary", tmp_path / "witness"


def append(pair, *, previous=None, meta=None, generation=0, allowed=True, files=None):
    return j.save(
        *pair,
        previous=previous,
        generation=generation,
        metadata={} if meta is None else meta,
        opponent_allowed=allowed,
        files={} if files is None else files,
    )


def receipt(path, at=-1):
    return sorted((path / "receipts").glob("*.json"))[at]


def test_cas_and_cutoff(pair):
    assert j.load(*pair) is None
    token = append(pair, meta={"pending_ids": ["p"]})
    with pytest.raises(ValueError, match="predecessor"):
        append(pair)
    with pytest.raises(ValueError, match="generation gap"):
        append(pair, previous=token, generation=2)
    with pytest.raises(ValueError, match="lost job"):
        append(pair, previous=token)
    second = append(
        pair,
        previous=token,
        generation=1,
        allowed=False,
        meta={"train_ids": ["p"], "replay_ids": ["p"]},
    )
    for prior in (token, None):
        with pytest.raises(ValueError, match="predecessor"):
            append(pair, generation=2, previous=prior, allowed=False)
    with pytest.raises(ValueError, match="irreversible"):
        append(pair, generation=2, previous=second)
    for meta in ({}, {"train_ids": ["x", "p"]}):
        with pytest.raises(ValueError, match="reordered"):
            append(pair, previous=second, generation=1, allowed=False, meta=meta)
    x = j.load(*pair, expected=second)
    assert not x["opponent_allowed"]
    assert x["metadata"]["replay_ids"] == ["p"]


@pytest.mark.parametrize(
    "meta",
    [
        {"train_ids": ["dup", "dup"]},
        {"eval_ids": ["dup", "dup"]},
        {"train_ids": ["seen"], "eval_ids": ["seen"]},
        {"pending_ids": ["p"], "eval_ids": ["p"]},
        {"replay_ids": ["unknown"]},
        {"eval_ids": [7]},
        {"train_ids": [""]},
        {"pending_ids": "bad"},
        {"nan": float("nan")},
        {"tuple": (1, 2)},
    ],
)
def test_bad_metadata(pair, meta):
    with pytest.raises(ValueError):
        append(pair, meta=meta)
    assert j.load(*pair) is None


@pytest.mark.parametrize(
    "generation,allowed", [(1, True), (False, True), (0, "false"), (0, 1)]
)
def test_strict_genesis(pair, generation, allowed):
    with pytest.raises(ValueError):
        append(pair, generation=generation, allowed=allowed)


@pytest.mark.parametrize("role", [0, 1])
def test_bad_receipt_and_read_only_fallback(pair, role):
    prev = append(pair)
    head = append(pair, previous=prev, generation=1, allowed=False)
    path = receipt(pair[role])
    record = json.loads(path.read_bytes())
    record["opponent_allowed"] = True
    path.write_bytes(j._encode(record))
    prior = j.load(*pair)
    assert prior["degraded"] and prior["receipt"] == prev
    assert not prior["opponent_allowed"]
    with pytest.raises(ValueError, match="unexpected"):
        j.load(*pair, expected=head)
    with pytest.raises(ValueError, match="read-only"):
        append(pair, previous=prev, generation=1)


@pytest.mark.parametrize("role", [0, 1])
def test_bad_data(pair, role, tmp_path):
    path = tmp_path / "input"
    path.write_bytes(b"one")
    prev = append(pair, files={"step.pt": path})
    path.write_bytes(b"two")
    latest = append(pair, files={"step.pt": path}, generation=1, previous=prev)
    victim = pair[role] / "objects" / j._digest(path)
    victim.write_bytes(b"corrupt")
    state = j.load(*pair)
    assert state["degraded"] and not state["opponent_allowed"]
    assert state["receipt"] == (prev if role else latest)
    assert state["files"]["step.pt"].read_bytes() == (b"one" if role else b"two")


def test_dedup_both_stores_and_bad_links(pair, tmp_path):
    path = tmp_path / "payload"
    path.write_bytes(b"same")
    first = append(pair, files={"model.pt": path})
    append(pair, files={"model.pt": path}, previous=first)
    for store in pair:
        assert len(list((store / "objects").iterdir())) == 1
    assert j.load(*pair)["files"]["model.pt"].read_bytes() == b"same"
    for bad in ("../outside", "/tmp", "x/y", "."):
        with pytest.raises(ValueError):
            append(pair, files={bad: path})
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular"):
        append(pair, files={"model.pt": link})


def test_interruption_and_stale_writer(pair):
    token = append(pair)
    head = append(pair, previous=token, generation=1, allowed=False)
    receipt(pair[0]).unlink()
    assert j.load(*pair, expected=head)["opponent_allowed"] is False
    assert receipt(pair[0]).read_bytes() == receipt(pair[1]).read_bytes()
    receipt(pair[1]).unlink()
    assert j.load(*pair)["degraded"]
    receipt(pair[0]).unlink()
    assert j.load(*pair)["degraded"] and not j.load(*pair)["opponent_allowed"]
    with pytest.raises(ValueError, match="unexpected"):
        j.load(*pair, expected=head)


def test_no_valid_fallback(pair):
    append(pair)
    receipt(pair[1]).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="verified"):
        j.load(*pair)


def test_identical_or_nested_stores(pair):
    for path in (pair[0], pair[0] / "backup"):
        with pytest.raises(ValueError, match="distinct"):
            j.load(pair[0], path)


def test_snapshot_source_changed(pair, tmp_path, monkeypatch):
    path = tmp_path / "source"
    path.write_bytes(b"before")

    def mutate(name):
        if name == "before_save":
            path.write_bytes(b"after")

    monkeypatch.setattr(j, "_point", mutate)
    with pytest.raises(ValueError, match="changed"):
        append(pair, files={"source": path})
    assert j.load(*pair) is None


def test_cutoff_damage(pair):
    append(pair, allowed=False)
    marker = pair[0] / "receipts" / "CUTOFF"
    marker.write_bytes(b"wrong")
    state = j.load(*pair)
    assert state["degraded"] and not state["opponent_allowed"]


def test_bad_lock(pair):
    pair[0].mkdir()
    pair[1].mkdir()
    a, b = (d / ".lock" for d in pair)
    a.touch()
    b.hardlink_to(a)
    with pytest.raises(ValueError, match="linked lock"):
        j.load(*pair)
