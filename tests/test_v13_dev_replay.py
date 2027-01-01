"""Busy workstation regressions. No external data, processes, CUDA or RC required."""

import json
import math
import sys

import pytest

from tools.v13 import dev_cost as cost
from tools.v13 import dev_replay as replay


def test_rank_boundary_and_units():
    row = [10, 8, 6, 9, 9, 8, 7, 6]
    assert cost.innovation(row) == 3
    assert cost.calibrate([row] * 18) == math.inf
    assert cost.calibrate([row] * 19) == 3
    assert cost.calibrate([[v * 1000 for v in row]] * 36) == 3000
    assert cost.calibrate([row] * 38 + [[1, 100] + [1] * 6]) == 3
    assert cost.calibrate([[8] * 8] * 19) == 0


@pytest.mark.parametrize(
    "row",
    [
        [],
        [1] * 7,
        [1] * 9,
        [1] * 7 + [float("nan")],
        [1] * 7 + [None],
        [-1] * 8,
        [0] * 8,
        [True] * 8,
    ],
)
def test_no_padding(row):
    with pytest.raises(ValueError):
        cost.calibrate([row])


def test_hold_when_uncertain():
    assert not cost.allow_optional(8_000_000, 1, math.inf)
    assert not cost.allow_optional(8_000_000, 1, -1)
    assert cost.allow_optional(1_250_021, 20, 1)
    assert not cost.allow_optional(1_250_020, 20, 1)
    assert cost.prefix([500_000] * 8, 6_000_000) == 1
    assert cost.prefix([500_000] + [8_000_000] * 7, 6_000_000) == 1


def test_tail_and_lost_opportunities():
    burst = [100_000, 7_000_000] + [1] * 6
    assert cost.evaluate([burst], 0)["over_budget_prefixes"] == 1
    assert cost.evaluate([burst], cost.innovation(burst))["over_budget_prefixes"] == 0
    out = cost.compare([[500_000] * 8], 6_000_000)
    assert out["rank"]["feasible_blocks_forgone"] == 7
    assert out["previous"]["feasible_blocks_forgone"] == 0
    assert cost.evaluate([[7_000_000] * 8], 0)["mandatory_alone_over"] == 1


def test_archive_digest_before_load(tmp_path):
    path = tmp_path / "invalid"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="unrecognized"):
        cost.historical(path)


def test_noninterchangeable_clocks():
    v = replay.request("chess", [], replay.A, 1, False, "virtual")
    w = replay.request("chess", [], replay.A, 1, True, "wall")
    assert v["budget_scope"] == "search" and v["virtual_clock_blocks"] == 10
    assert "budget_reserve_us" not in v and "hard_budget" not in v
    assert (
        w["budget_scope"] == "request"
        and w["budget_reserve_us"] == 1250
        and w["hard_budget"]
    )
    assert not any(k.startswith("virtual") for k in w)
    with pytest.raises(ValueError):
        replay.request("chess", [], replay.A, 1, False, "wall")


def quartet(j):
    return [
        dict(
            model="m",
            lane="go9_cn",
            clock="wall",
            j=j,
            arm=a,
            slot=i,
            request=dict(moves=[], seed=1),
            rtt_ns=8_000_000 + 7 * i + 101 * (i % 2) + 9 * (a == replay.A),
        )
        for i, a in enumerate(replay.schedule(j))
    ]


@pytest.mark.parametrize("j", [0, 1])
def test_balanced_affine_slot_and_server_effects(j):
    q = quartet(j)
    assert replay.contrast(q) == 9
    q[1]["request"]["seed"] += 1
    with pytest.raises(ValueError):
        replay.contrast(q)
    with pytest.raises(ValueError):
        replay.contrast(q[:3])


def test_deadline_ties_and_repeat_mutation():
    q = quartet(0)
    wall = replay.summarize(q)
    assert wall[replay.A]["above_8ms"] == 2
    q[0]["rtt_ns"] = 8_000_000
    assert replay.summarize(q)[replay.A]["above_8ms"] == 1
    for r in q:
        r.update(
            clock="virtual",
            response=dict(
                chosen_idx=1,
                visit_probs=[[1, 1.0]],
                root_value=0.0,
                blocks=10,
                sims_total=160,
            ),
        )
    assert replay.summarize(q)["repeat_mismatches"] == 0
    q[3]["response"]["root_value"] = 0.1
    assert replay.summarize(q)["repeat_mismatches"] == 1


@pytest.mark.parametrize("fails", [False, True])
def test_no_promotion_or_receipt(monkeypatch, tmp_path, fails):
    def fake_execute(mode, out, result, binary):
        if fails:
            raise RuntimeError("injected")
        result["ambient"] = {"ok": False}

    monkeypatch.setattr(replay, "OUT", tmp_path / "dev")
    monkeypatch.setattr(replay, "execute", fake_execute)
    monkeypatch.setattr(sys, "argv", ["dev_replay", "ambient"])
    if fails:
        with pytest.raises(RuntimeError):
            replay.main()
    else:
        assert replay.main() == 75
    (path,) = list(tmp_path.rglob("*.json"))
    result = json.loads(path.read_text())
    assert path.name == "dev_summary.json"
    assert result["status"] == ("INCOMPLETE" if fails else "DIAGNOSTIC_ONLY")
    assert (
        result["eligible_for_confirmation"] is result["eligible_for_release"] is False
    )


def test_refuse_official_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(replay, "RUN", tmp_path)
    monkeypatch.setattr(replay, "OUT", tmp_path / "attempt-1")
    monkeypatch.setattr(sys, "argv", ["dev_replay", "cpu"])
    with pytest.raises(ValueError, match="isolated"):
        replay.main()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        {"visit_probs": [[5, 0.5], [5, 0.5]]},
        {"visit_probs": [[5, 0.5], [6, 0.5]]},
        {"move": 6},
        {"budget_reserve_us": 0},
        {"search_budget_us": 6751},
    ],
)
def test_bad_semantics(bad):
    request = replay.request("chess", [], replay.A, 1, True, "wall")
    response = dict(
        chosen_idx=5,
        move=119,
        visit_probs=[[5, 1.0]],
        search_budget_us=6750,
        budget_reserve_us=1250,
    )
    legal = {5: [119, "a2a3"]}
    replay.verify_semantics(request, response, legal)
    with pytest.raises(ValueError):
        replay.verify_semantics(request, {**response, **bad}, legal)
