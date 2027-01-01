"""Pure contracts for Origin152 external routing, scoring and input identities."""

import copy
import hashlib
import json
import math
import time
from pathlib import Path
import pytest
import external152 as x


def test_frozen_cell_cardinality_and_pairing():
    cells = x.cells()
    assert len(cells) == 76
    core = [c for c in cells if c["panel"] == "core"]
    extra = [c for c in cells if c["panel"] == "specialist"]
    assert len(core) == 68 and len(extra) == 8
    assert len({c["lane"] for c in core}) == 17
    assert {c["engine"] for c in core} == {
        "Stockfish",
        "GNU Go",
        "Rapfi",
        "Pons",
        "MoHex",
        "OpenSpiel",
    }
    assert len({c["id"] for c in cells}) == 76
    for panel, lane, engine in {(c["panel"], c["lane"], c["engine"]) for c in cells}:
        rows = [
            c
            for c in cells
            if (c["panel"], c["lane"], c["engine"]) == (panel, lane, engine)
        ]
        assert {(c["arm"], c["own_first"]) for c in rows} == {
            (a, col) for a in ("baseline", "adaptive") for col in (True, False)
        }
        assert len({c["seed"] for c in rows}) == 1
        assert all(c["native_cap"] == 16 and c["wall_seconds"] == 120 for c in rows)
    assert "gomoku7" not in x.LANE_ENGINE and "go9_kr" not in x.LANE_ENGINE


def test_opening_spec_is_shallow_and_outcome_free():
    spec = x.static_spec()
    assert spec["opening_depths"]["gravity_connect4"] == 10
    assert (
        spec["opening_depths"]["hex5"] == 2 and spec["opening_depths"]["tictactoe"] == 2
    )
    assert spec["native_model_seed"] == 1525101 and spec["native_model_arm"] == "M"
    assert spec["max_workers"] == 1


@pytest.mark.parametrize(
    "n,skip", [(5, True), (9, True), (13, True), (19, True), (5, False)]
)
def test_coordinate_roundtrip_and_pass(n, skip):
    for a in range(n * n + 1):
        assert x.parse_coord(x.coords(a, n, skip), n, skip) == a
    assert x.parse_coord("resign", n, skip) is None
    with pytest.raises((x.RuleError, ValueError)):
        x.parse_coord("Z99", n, skip)


def test_chess_typed_alias_never_resolved_by_policy_only():
    state = {
        "legal": [
            {"move_id": 1, "wire": "e1g1", "policy_idx": 9},
            {"move_id": 2, "wire": "e1h1", "policy_idx": 9},
        ]
    }
    assert x.typed(state, wire="e1h1")["move_id"] == 2
    with pytest.raises(x.RuleError):
        x.typed(state, policy_idx=9)
    with pytest.raises(x.RuleError):
        x.typed(state, move_id=3)


def test_fnv_known_vector_and_exact_history():
    assert x.fnv_bytes(b"hello") == "a430d84680aabd0b"
    assert x.transcript_digest({"komi": 7.5}, [2, 3]) != x.transcript_digest(
        {"komi": 7.5}, [3, 2]
    )
    assert x.transcript_digest({"komi": 7.5}, [2, 3]) != x.transcript_digest(
        {"komi": 6.5}, [2, 3]
    )


def test_placement_history_rejects_duplicate_and_bad_index():
    b = x.board_from_history([3, 17, 8], 7)
    assert [b[3], b[17], b[8]] == [1, 2, 1]
    for history in ([3, 3], [-1], [49]):
        with pytest.raises(x.RuleError):
            x.board_from_history(history, 7)


def nnue_line(board, seq=4, side=1):
    legal = [i for i, v in enumerate(board) if not v]
    policy = [0.0] * 225
    for i in legal:
        policy[i] = 1 / len(legal)
    return (
        "QZ_RESULT "
        + str(seq)
        + " "
        + str(sum(bool(v) for v in board))
        + " "
        + str(side)
        + " "
        + " ".join(map(str, [0.4, 0.35, 0.25] + policy))
    )


def test_nnue_identity_distribution_and_occupancy():
    board = x.board_from_history([4, 8], 15)
    line = nnue_line(board)
    row = x.parse_nnue(line, 4, board, 1)
    assert row["value"] == pytest.approx(0.05) and sum(row["policy"]) == pytest.approx(
        1
    )
    with pytest.raises(x.RuleError):
        x.parse_nnue(line, 5, board, 1)
    with pytest.raises(x.RuleError):
        x.parse_nnue(line, 4, board, -1)
    tokens = line.split()
    tokens[7 + 4] = ".01"
    with pytest.raises(x.RuleError):
        x.parse_nnue(" ".join(tokens), 4, board, 1)
    tokens = line.split()
    tokens[4] = "nan"
    with pytest.raises(x.RuleError):
        x.parse_nnue(" ".join(tokens), 4, board, 1)


def test_masked_policy_cannot_choose_illegal_and_tie_is_fixed():
    assert x.masked_argmax([9, 0.1, 0.5, 0.5], [1, 2, 3]) == 2
    with pytest.raises(x.RuleError):
        x.masked_argmax([0, 0], [0, 1])
    with pytest.raises(x.RuleError):
        x.masked_argmax([1, float("nan")], [0, 1])


def test_disjointness_checks_full_feature_and_semantic():
    excluded = [{"keys": {"full": "a", "feature": "b", "semantic": "c"}}]
    assert x.overlaps({"full": "x", "feature": "b", "semantic": None}, excluded)
    assert x.overlaps({"full": "x", "feature": "y", "semantic": "c"}, excluded)
    assert not x.overlaps({"full": "x", "feature": "y", "semantic": None}, excluded)


def test_censors_and_crashes_are_never_draws_or_losses():
    rows = [
        dict(native_wdl=None, status=status)
        for status in (
            "CENSORED_PLY",
            "CENSORED_WALL",
            "EXECUTION_FAILED",
            "RULE_INCOMPATIBLE",
            "BLOCKED_MODEL",
        )
    ]
    t = x.tally(rows)
    assert (t["N"], t["unscored"], t["W"], t["D"], t["L"]) == (5, 5, 0, 0, 0)


def test_opening_conversion_is_separate_from_searched_win():
    record = dict(
        cell={"panel": "core"},
        native_wdl=1,
        moves=[{"native_turn": True, "receipt": {}}],
        external_search_count=0,
    )
    x.finalize_counts(record)
    assert (
        record["zero_opponent_search_win"] and not record["win_after_opponent_search"]
    )
    record["external_search_count"] = 1
    x.finalize_counts(record)
    assert (
        not record["zero_opponent_search_win"] and record["win_after_opponent_search"]
    )
    record["cell"]["panel"] = "specialist"
    x.finalize_counts(record)
    assert record["zero_opponent_search_win"] is None


def test_immutable_json_preserves_completed_receipt(tmp_path):
    path = tmp_path / "row.json"
    x.write_once(path, {"outcome": None})
    before = path.read_bytes()
    x.write_once(path, {"outcome": None})
    assert path.read_bytes() == before
    with pytest.raises(RuntimeError):
        x.write_once(path, {"outcome": 1})
    assert path.read_bytes() == before


def make_search(tmp_path):
    model = tmp_path / "fresh.bin"
    model.write_bytes(b"fresh fitted bytes")
    fp = x.model_fingerprint(str(model))
    move = {"move_id": 2, "policy_idx": 2, "wire": "2"}
    state = {"n_actions": 9, "legal": [move]}
    sr = dict(
        arm_semantics=x.ARM_SEMANTICS["adaptive"],
        requested_iters=16,
        model_path=str(model),
        model_bytes=fp["bytes"],
        model_digest=fp["fnv1a64"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
        iterations=12,
        revalidation_forwards=4,
        work_tokens_used=16,
        evaluator_calls=17,
        n_actions=9,
        chosen=move,
        memory={"stale_evaluator_hits": 0},
    )
    return model, state, sr


def test_search_enforces_loaded_bytes_budget_and_typed_move(tmp_path):
    model, state, sr = make_search(tmp_path)
    x.validate_search(sr, state, "adaptive", model)
    for key, value in [
        ("model_digest", "ffffffffffffffff"),
        ("requested_iters", 32),
        ("work_tokens_used", 17),
        ("evaluator_calls", 18),
        ("arm_semantics", "candidate"),
    ]:
        bad = copy.deepcopy(sr)
        bad[key] = value
        with pytest.raises(x.RuleError):
            x.validate_search(bad, state, "adaptive", model)
    bad = copy.deepcopy(sr)
    bad["chosen"]["wire"] = "wrong"
    with pytest.raises(x.RuleError):
        x.validate_search(bad, state, "adaptive", model)


def test_actual_fit_binding_rejects_missing_updates_and_initial_alias(
    tmp_path, monkeypatch
):
    model = tmp_path / "M.bin"
    model.write_bytes(b"real changed checkpoint")
    monkeypatch.setattr(x, "model_path", lambda lane: model)
    fit = dict(
        status="completed",
        lane="tictactoe",
        seed=1525101,
        arm="M",
        steps=48,
        updates=48,
        initial_sha256="oldbytes",
        final_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        model_alias_init=False,
        parameter_delta_l2=0.03,
        changed_parameters=12,
        model_path=str(model),
    )
    receipt = model.with_suffix(".fit.json")
    receipt.write_text(json.dumps(fit))
    assert x.check_fit("tictactoe")["updates"] == 48
    fit["updates"] = 0
    receipt.write_text(json.dumps(fit))
    with pytest.raises(x.RuleError):
        x.check_fit("tictactoe")
    fit["updates"] = 48
    fit["model_alias_init"] = True
    receipt.write_text(json.dumps(fit))
    with pytest.raises(x.RuleError):
        x.check_fit("tictactoe")


def test_lines_reaps_only_owned_protocol_process(tmp_path):
    log = tmp_path / "protocol.jsonl"
    process = x.Lines(
        [
            x.PY,
            "-c",
            'import sys; print("READY", flush=True); print(sys.stdin.readline().strip(), flush=True)',
        ],
        log,
    )
    assert process.line(time.monotonic() + 5) == "READY"
    process.send("HELLO")
    assert process.line(time.monotonic() + 5) == "HELLO"
    assert process.close(None) == 0
    assert process not in x.LIVE_LINES
    assert json.loads(log.read_text().splitlines()[-1])["returncode"] == 0


def test_pons_timeout_preserves_actual_exit_and_partial_output(tmp_path, monkeypatch):
    class TimedProcess:
        returncode = None
        killed = False

        def communicate(self, data=None, timeout=None):
            if not self.killed:
                raise x.subprocess.TimeoutExpired(["pons"], timeout, output="partial")
            return "partial final stdout", "deadline stderr"

        def kill(self):
            self.killed = True
            self.returncode = -9

    process = TimedProcess()
    monkeypatch.setattr(x.subprocess, "Popen", lambda *args, **kwargs: process)
    log = tmp_path / "pons.jsonl"
    with pytest.raises(TimeoutError):
        x.pons_move([2, 3], time.monotonic() + 5, log)
    row = json.loads(log.read_text())
    assert row["timed_out"] and row["returncode"] == -9
    assert (
        row["stdout"] == "partial final stdout" and row["stderr"] == "deadline stderr"
    )


@pytest.mark.parametrize(
    "n,lane,config",
    [(7, "gomoku7", {"win_length": 4}), (15, "rapfi15", {"rule": "Freestyle"})],
)
def test_specialist_uses_actual_native_board_record_field(n, lane, config):
    history = [0, 8, 3, 17]
    board = x.board_from_history(history, n)
    state = dict(
        lane=lane,
        terminal=False,
        config=config,
        history=history,
        current_player=1,
        metadata={"board_record": board},
    )
    assert x.specialist_board(state, n) == board
    bad = copy.deepcopy(state)
    bad["metadata"] = {"board": board}
    with pytest.raises(x.RuleError):
        x.specialist_board(bad, n)
    bad = copy.deepcopy(state)
    bad["history"] = [0, 8, 3, 18]
    with pytest.raises(x.RuleError):
        x.specialist_board(bad, n)


def test_evaluator_counts_distinguish_answered_error_and_pending():
    good = {"cmd": "search", "receipt": {"ok": True, "search": {"evaluator_calls": 7}}}
    answered_error = {
        "cmd": "search",
        "receipt": {"ok": False, "error": "panic after possible evaluator work"},
    }
    no_search = {"cmd": "open", "receipt": {"ok": True}}
    normal = x.count_answered_evaluations([no_search, good], None)
    assert (
        normal["physical_evaluator_calls"] == 7
        and normal["complete_physical_evaluator_calls"] == 7
    )
    assert (
        normal["physical_evaluator_calls_complete"]
        and not normal["physical_evaluator_calls_unknown"]
    )
    error = x.count_answered_evaluations([good, answered_error], None)
    assert (
        error["answered_physical_evaluator_calls"] == 7
        and error["unreported_answered_search_calls"] == 1
    )
    assert (
        error["complete_physical_evaluator_calls"] is None
        and error["physical_evaluator_calls_unknown"]
    )
    assert not error["physical_evaluator_calls_complete"]
    pending = x.count_answered_evaluations([good], {"cmd": "search"})
    assert (
        pending["inflight_evaluator_calls"] is None
        and pending["complete_physical_evaluator_calls"] is None
    )
    assert (
        x.count_answered_evaluations([good], {"cmd": "inspect"})[
            "complete_physical_evaluator_calls"
        ]
        == 7
    )
    for value in (None, -1, True, "7", float("nan")):
        malformed = {"cmd": "search", "receipt": {"search": {"evaluator_calls": value}}}
        assert (
            x.count_answered_evaluations([malformed], None)[
                "unreported_answered_search_calls"
            ]
            == 1
        )


def test_source_amendment_preserves_openings_and_only_one_source(tmp_path, monkeypatch):
    source = tmp_path / "external152.py"
    source.write_text("new source")
    old_source = tmp_path / "old_source.py"
    old_source.write_text("old source")
    monkeypatch.setattr(x, "OUT", tmp_path)
    monkeypatch.setattr(x, "__file__", str(source))
    plan = {
        "locks": {str(source): x.sha(old_source)},
        "openings": {"tictactoe": [2, 6]},
        "opening_evidence": {"calls": 0},
    }
    plan_path = tmp_path / "PLAN.json"
    plan_path.write_text(json.dumps(plan))
    snapshot = tmp_path / "PLAN.before.json"
    snapshot.write_bytes(plan_path.read_bytes())
    amendment = dict(
        original_plan_sha256=x.sha(plan_path),
        original_plan_snapshot=str(snapshot),
        opening_panel_sha256=x.opening_panel_sha256(plan),
        changes=[
            dict(
                path=str(source),
                before_sha256=x.sha(old_source),
                after_sha256=x.sha(source),
                before_snapshot=str(old_source),
            )
        ],
    )
    path = tmp_path / "SOURCE_BINDING_AMENDMENT01.json"
    path.write_text(json.dumps(amendment))
    assert x.verify_plan_locks(plan)["source_sha256"] == x.sha(source)
    changed = copy.deepcopy(plan)
    changed["openings"]["tictactoe"] = [2, 7]
    with pytest.raises(x.RuleError):
        x.verify_plan_locks(changed)
    amendment["changes"].append(dict(amendment["changes"][0]))
    path.write_text(json.dumps(amendment))
    with pytest.raises(x.RuleError):
        x.verify_plan_locks(plan)
