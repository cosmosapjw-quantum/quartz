"""The legacy A/B accepted equal missing fields, even on two error responses."""

import pytest

SHA = "a" * 64
GOOD = dict(
    move=1,
    chosen_idx=1,
    move_str="1",
    root_value=0.5,
    blocks=2,
    sims_total=32,
    visit_probs=[[1, 0.75], [2, 0.25]],
    evaluator_sha256=SHA,
    evaluator_loaded=True,
    clock="virtual",
    budget_scope="search",
)


def check(ref, cand):
    from tools.release.v12_evidence import compare

    compare([1], ref, cand, SHA, {1: {1, 2}})


def test_positive():
    check([(1, GOOD)], [(1, GOOD)])


@pytest.mark.parametrize(
    "patch",
    [
        {"visit_probs": None},
        {"error": "timeout"},
        {"error_code": "bad"},
        {"root_value": float("nan")},
        {"visit_probs": [[1, 0.99]]},
        {"visit_probs": [[3, 1.0]]},
        {"visit_probs": [[1, 0.5], [1, 0.5]]},
        {"visit_probs": [[1, float("nan")]]},
        {"visit_probs": [[1, 2], [2, -1]]},
        {"chosen_idx": 3},
        {"evaluator_sha256": "b" * 64},
        {"evaluator_loaded": False},
        {"move_str": None},
        {"sims_total": True},
        {"clock": "wall"},
    ],
)
def test_equal_invalid(patch):
    row = {k: v for k, v in (GOOD | patch).items() if v is not None}
    with pytest.raises(ValueError):
        check([(1, row)], [(1, row)])


@pytest.mark.parametrize(
    "rows", [[], [(2, GOOD)], [(1, GOOD)] * 2, [(1, GOOD | {"root_value": 0.6})]]
)
def test_join(rows):
    with pytest.raises(ValueError):
        check([(1, GOOD)], rows)


def test_config():
    from tools.release.v12_evidence import configured

    for cfg in (
        {},
        {"configured": False},
        {"configured": True, "evaluator_sha256": "b" * 64},
    ):
        with pytest.raises(ValueError):
            configured(cfg, SHA)


def test_withdrawn():
    from tools.release.v12_evidence import withdrawals, fold

    lines = [
        b'{"tag":"c14","accepted_equivalence":true}\n',
        b'{"tag":"c14_vs_v110","accepted_equivalence":true}\n',
    ]
    events = withdrawals(lines, SHA)
    assert not any(fold(lines, events, SHA).values())
    for bad in (
        [],
        events[:1],
        events[::-1],
        events + events,
        [events[0] | {"refs": []}, events[1]],
    ):
        with pytest.raises(ValueError):
            fold(lines, bad, SHA)
    with pytest.raises(ValueError):
        fold([lines[0] + b" ", lines[1]], events, SHA)


def test_withdrawal_does_not_rewrite_other_cpu_results():
    from tools.release.v12_evidence import withdrawals, fold

    lines = [
        b'{"tag":"c14","accepted_equivalence":true}\n',
        b'{"tag":"c14_vs_v110","accepted_equivalence":true}\n',
        b'{"tag":"c14r","accepted_equivalence":true}\n',
    ]
    events = withdrawals(lines, SHA)
    assert fold(lines, events, SHA) == {
        "c14": False,
        "c14_vs_v110": False,
        "c14r": True,
    }
    with pytest.raises(ValueError):
        fold(lines, events, "b" * 64)


def test_diagnostic_probe_is_opt_in():
    import json
    import os
    import subprocess

    if "QUARTZ_PROBE" not in os.environ:
        pytest.skip("requires diagnostic binary")
    q = dict(
        cmd="move",
        game="tictactoe",
        moves=[0],
        diagnostic_legal_only=True,
        controller_mode="quartz_prod",
        virtual_clock_blocks=2,
    )
    for enabled in ("0", "1"):
        p = subprocess.run(
            [os.environ["QUARTZ_PROBE"], "--server"],
            text=True,
            input=json.dumps(q) + "\n",
            capture_output=True,
            check=True,
            env=dict(os.environ, QUARTZ_V12_RULES_PROBE=enabled),
        )
        r = json.loads(p.stdout)
        if enabled == "1":
            assert set(dict(r["actions"])) == set(range(1, 9))
        else:
            assert "actions" not in r and "chosen_idx" in r


def test_replay_rejects_whole_pair_omission(tmp_path):
    from tools.release.replay_v12 import inspect

    trace = tmp_path / "empty.jsonl"
    trace.write_text("")
    with pytest.raises(ValueError, match="missing request"):
        inspect(trace, SHA, SHA, SHA)


def test_block_log_is_a_side_channel(tmp_path):
    import os
    import subprocess
    import json

    if "QUARTZ_PROBE" not in os.environ:
        pytest.skip("requires diagnostic binary")
    log = tmp_path / "blocks.jsonl"
    q = dict(
        cmd="move",
        game="tictactoe",
        moves=[0],
        virtual_clock_blocks=3,
        virtual_clock_step_ns=500000,
        controller_mode="quartz_prod",
        seed=9,
    )
    result = subprocess.run(
        [os.environ["QUARTZ_PROBE"], "--server"],
        text=True,
        input=(json.dumps(q) + "\n") * 2,
        capture_output=True,
        check=True,
        env=dict(os.environ, QUARTZ_V12_BLOCK_LOG=str(log)),
    )
    responses = list(map(json.loads, result.stdout.splitlines()))
    samples = list(map(json.loads, log.read_text().splitlines()))
    assert len(samples) == len(responses) == 2
    for reply, blocks in zip(responses, samples, strict=True):
        assert len(blocks) == reply["blocks"] == 3
        assert all(b["cost_ns"] > 0 for b in blocks)
        assert all(
            a["start_ns"] + a["cost_ns"] <= b["start_ns"]
            for a, b in zip(blocks, blocks[1:])
        )
        assert "block_trace" not in reply
