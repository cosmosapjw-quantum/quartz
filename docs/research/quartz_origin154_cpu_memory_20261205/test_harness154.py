import math
import pytest
import harness154 as H


@pytest.fixture
def archive(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "ROOT", tmp_path)
    monkeypatch.setattr(H, "D", tmp_path)
    monkeypatch.setattr(H, "PATH", tmp_path / "h.json")
    H.write(
        H.PATH,
        {
            "parent": {"candidates": {"p": {"log_priority": -0.8}}},
            "candidates": {
                "a": {"id": "a", "log_priority": 0.0},
                "b": {"id": "b", "log_priority": 0.0},
            },
            "evidence": {},
            "components": {},
            "stage_history": [],
        },
    )
    artifact = tmp_path / "result.json"
    artifact.write_text("{}")
    context = {
        k: "a" * 64
        for k in ("plan_sha256", "binary_sha256", "scoring_sha256", "panel_sha256")
    }
    context.update(resource_estimand="full_cpu_fixed_logical", kind="cost")
    return artifact, context


def test_reencoded_receipt_cannot_recredit_semantic_trial(archive):
    artifact, context = archive
    H.credit("a", context, {"paired-cell-1": "b" * 64}, artifact, 0.2, {"ratio": 0.9})
    artifact.write_text('{"format_changed":true}')
    with pytest.raises(AssertionError):
        H.credit("a", context, {"paired-cell-1": "c" * 64}, artifact, 0.2, {})
    assert len(H.read(H.PATH)["components"]) == 1


def test_resource_contexts_remain_explicit(archive):
    artifact, context = archive
    H.credit("a", context, {"cell": "b" * 64}, artifact, 0.2, {})
    other = dict(
        context, kind="weight_game", resource_estimand="fixed_search_trained_weights"
    )
    H.credit("a", other, {"cell": "b" * 64}, artifact, 0.0, {})
    h = H.read(H.PATH)
    assert len(h["evidence"]) == 2 and len(h["components"]) == 2
    assert len({r["context"]["resource_estimand"] for r in h["evidence"].values()}) == 2


def test_missing_plan_lock_blocks_score(archive):
    artifact, context = archive
    context.pop("plan_sha256")
    with pytest.raises(AssertionError):
        H.credit("a", context, {"cell": "b" * 64}, artifact, 0.2, {})


def test_nonfinite_priority_and_fake_digest_rejected(archive):
    artifact, context = archive
    with pytest.raises(AssertionError):
        H.credit("a", context, {"cell": "b" * 64}, artifact, float("nan"), {})
    with pytest.raises(AssertionError):
        H.credit("a", context, {"cell": "x" * 64}, artifact, 0.0, {})


def test_exploration_floor_and_stage_without_performance_credit(archive):
    artifact, context = archive
    H.credit("a", context, {"cell": "b" * 64}, artifact, -1.0, {})
    h = H.read(H.PATH)
    assert all(c["proposal_weight"] >= 0.1 for c in h["candidates"].values())
    assert math.isclose(
        sum(c["proposal_weight"] for c in h["candidates"].values()), 1.0
    )
    H.update(
        "C99",
        {"id": "reserve", "name": "unimplemented", "status": "reserve"},
        "derived",
        artifact,
    )
    h = H.read(H.PATH)
    assert (
        h["evidence"][h["stage_history"][0]["evidence"]]["performance_credit"] is False
    )
    assert h["candidates"]["a"]["log_priority"] == -1.0


def test_empirical_ledger_replays_candidate_priority_without_external_state(archive):
    artifact, context = archive
    H.credit("a", context, {"cell1": "b" * 64}, artifact, 0.2, {})
    H.credit("b", context, {"cell2": "c" * 64}, artifact, -0.4, {})
    H.credit("a", context, {"cell3": "d" * 64}, artifact, -0.1, {})
    h = H.read(H.PATH)
    priorities = {"a": 0.0, "b": 0.0}
    rows = sorted(h["evidence"].values(), key=lambda v: v["empirical_sequence"])
    assert [v["empirical_sequence"] for v in rows] == [1, 2, 3]
    for v in rows:
        candidate = v["candidate"]
        assert v["log_priority_before"] == priorities[candidate]
        priorities[candidate] = max(-4.0, min(4.0, priorities[candidate] + v["score"]))
        assert priorities[candidate] == v["log_priority_after"]
    assert priorities == {k: v["log_priority"] for k, v in h["candidates"].items()}


def test_lineage_transfer_is_a_logged_prior_and_cannot_recredit_another_candidate(
    archive,
):
    artifact, context = archive
    H.update("R99", {"id": "c", "name": "new", "lineage": ["p"]}, "derived", artifact)
    h = H.read(H.PATH)
    assert h["candidates"]["c"]["initial_log_priority"] == pytest.approx(-0.2)
    assert h["candidates"]["c"]["log_priority"] == pytest.approx(-0.2)
    H.credit("a", context, {"same_trial": "b" * 64}, artifact, 0.1, {})
    with pytest.raises(AssertionError):
        H.credit("c", context, {"same_trial": "b" * 64}, artifact, 0.1, {})
