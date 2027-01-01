"""Implementation tests only: no native search, fitting or external games."""

import copy
import json
from pathlib import Path

import pytest

import external153 as x


def make_model(path, suffix=b"unit-fixture"):
    path.write_bytes(
        b"QZ139MLP"
        + (256).to_bytes(4, "little")
        + (32).to_bytes(4, "little")
        + (9).to_bytes(4, "little")
        + suffix
    )
    return path


def make_search(tmp_path, arm="reinvest153", iterations=15, calls=16):
    model = make_model(tmp_path / "R.bin")
    fp = x.fingerprint(model)
    move = dict(move_id=2, policy_idx=2, wire="2")
    state = dict(n_actions=9, terminal=False, legal=[move])
    search = dict(
        arm=arm,
        arm_semantics=x.ARM_SEMANTICS[arm],
        requested_iters=16,
        physical_cap=16,
        logical_limit=32,
        physical_budget_used=calls,
        iterations=iterations,
        evaluator_calls=calls,
        root_evaluator_calls=1,
        iteration_evaluator_calls=calls - 1,
        work_tokens_used=iterations,
        root_visits=iterations,
        root_visits_delta=iterations,
        revalidation_forwards=0,
        stop_reason="physical_evaluator_cap" if calls == 16 else "logical_safety_cap",
        n_actions=9,
        chosen=move,
        policy=[dict(visits=iterations, prob=1.0)],
        model_path=str(model),
        model_bytes=fp["bytes"],
        model_digest=fp["fnv1a64"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
        memory={
            key: 0
            for key in (
                "initial_live_visits",
                "initial_live_w",
                "initial_live_m2",
                "historical_visits_imported",
                "stale_evaluator_hits",
            )
        },
    )
    return model, state, search


def test_frozen_routes_pairing_colors_and_declared_cost_caps():
    rows = x.cells()
    assert len(rows) == len({c["id"] for c in rows}) == 76
    assert len([c for c in rows if c["panel"] == "core"]) == 68
    assert len({c["lane"] for c in rows}) == 18
    assert {c["engine"] for c in rows} == {
        "Stockfish",
        "GNU Go",
        "MoHex",
        "Rapfi",
        "Pons",
        "OpenSpiel",
        "NN7_X1_policy",
        "Rapfi_NNUE_policy",
    }
    for route in {(c["panel"], c["lane"], c["engine"]) for c in rows}:
        paired = [c for c in rows if (c["panel"], c["lane"], c["engine"]) == route]
        assert {(c["arm"], c["own_first"]) for c in paired} == {
            (a, color)
            for a in ("physical153", "reinvest153")
            for color in (True, False)
        }
        assert len({c["seed"] for c in paired}) == 1
        assert all(c["native_cap"] == 16 for c in paired)
        assert all(
            c["wall_seconds"] == (240 if c["panel"] == "specialist" else 180)
            for c in paired
        )
    assert not (
        {"go9_kr", "go13_kr", "go19_kr", "gomoku15_omok", "gomoku15_caro"}
        & {c["lane"] for c in rows}
    )


@pytest.mark.parametrize(
    "arm,n,calls",
    [
        ("physical153", 15, 16),
        ("reinvest153", 30, 16),
        ("reinvest153", 32, 3),
        ("reinvest153", 32, 16),
    ],
)
def test_physical_root_inclusion_reinvestment_and_cap_precedence(
    tmp_path, arm, n, calls
):
    model, state, sr = make_search(tmp_path, arm, n, calls)
    x.validate_search(sr, state, arm, model)


@pytest.mark.parametrize(
    "field,value",
    [
        ("physical_budget_used", 15),
        ("root_evaluator_calls", 0),
        ("iteration_evaluator_calls", 16),
        ("evaluator_calls", 17),
        ("logical_limit", 16),
        ("physical_cap", 17),
        ("requested_iters", 32),
        ("root_visits", 14),
        ("root_visits_delta", 14),
        ("work_tokens_used", 16),
        ("revalidation_forwards", 1),
        ("iterations", True),
        ("stop_reason", "logical_safety_cap"),
        ("model_digest", "wrong"),
        ("arm_semantics", "adaptive152_eager_structural"),
        ("arm", "physical153"),
    ],
)
def test_rejects_wrong_counts_stale_contract_and_loaded_identity(
    tmp_path, field, value
):
    model, state, sr = make_search(tmp_path)
    sr[field] = value
    with pytest.raises(x.RuleError):
        x.validate_search(sr, state, "reinvest153", model)


def test_rejects_early_stop_imported_visits_illegal_move_and_policy_mass(tmp_path):
    model, state, sr = make_search(tmp_path, iterations=31, calls=4)
    with pytest.raises(x.RuleError, match="stop"):
        x.validate_search(sr, state, "reinvest153", model)
    model, state, sr = make_search(tmp_path)
    mutations = [
        lambda q: q["memory"].update(historical_visits_imported=1),
        lambda q: q["memory"].update(stale_evaluator_hits=1),
        lambda q: q["chosen"].update(wire="wrong"),
        lambda q: q["policy"][0].update(visits=14),
        lambda q: q["policy"][0].update(prob=float("nan")),
    ]
    for mutation in mutations:
        bad = copy.deepcopy(sr)
        mutation(bad)
        with pytest.raises(x.RuleError):
            x.validate_search(bad, state, "reinvest153", model)


def test_terminal_native_zero_work_without_a_model_file(tmp_path):
    model, state, sr = make_search(tmp_path)
    state.update(terminal=True, legal=[])
    for key in (
        "physical_budget_used",
        "iterations",
        "evaluator_calls",
        "root_evaluator_calls",
        "iteration_evaluator_calls",
        "work_tokens_used",
        "root_visits",
        "root_visits_delta",
    ):
        sr[key] = 0
    sr.update(stop_reason="native_terminal", chosen=None, policy=[])
    for key in ("model_path", "model_bytes", "model_digest", "model_digest_kind"):
        del sr[key]
    missing = tmp_path / "not-loaded.bin"
    x.validate_search(sr, state, "reinvest153", missing)
    sr["physical_budget_used"] = 1
    with pytest.raises(x.RuleError):
        x.validate_search(sr, state, "reinvest153", missing)


def test_model_identity_cache_invalidates_when_same_path_changes(tmp_path):
    model = make_model(tmp_path / "R.bin")
    old = x.fingerprint(model)
    make_model(model, b"different-model-fixture-bytes")
    assert x.fingerprint(model)["sha256"] != old["sha256"]


def test_actual_fit_requires_48_updates_exact_receipt_and_changed_bytes(
    tmp_path, monkeypatch
):
    model = make_model(tmp_path / "R.bin")
    monkeypatch.setattr(x, "model_path", lambda lane: model)
    monkeypatch.setattr(x, "D", tmp_path)
    monkeypatch.setattr(x, "RUN", tmp_path)
    plan = tmp_path / "PLAN153.json"
    plan.write_text('{"unit_fixture": "learning plan"}')
    teacher = tmp_path / "learning153/teachers/tictactoe.json"
    teacher.parent.mkdir(parents=True)
    teacher.write_text('{"unit_fixture": "teacher receipt"}')
    initial = make_model(tmp_path / "init.bin", b"unit-initial-model")
    fit = dict(
        lane="tictactoe",
        seed=1535101,
        arm="R",
        status="completed",
        updates=48,
        initial_sha256=x.sha(initial),
        final_sha256=x.sha(model),
        model_path=str(model),
        plan_sha256=x.sha(plan),
        teacher_sha256=x.sha(teacher),
    )
    path = model.with_suffix(".fit.json")
    path.write_text(json.dumps(fit))
    assert x.check_fit("tictactoe")["updates"] == 48
    for key, value in (
        ("updates", 0),
        ("seed", 1525101),
        ("arm", "M"),
        ("initial_sha256", fit["final_sha256"]),
        ("final_sha256", "f" * 64),
    ):
        bad = dict(fit)
        bad[key] = value
        path.write_text(json.dumps(bad))
        with pytest.raises(x.RuleError):
            x.check_fit("tictactoe")


@pytest.mark.parametrize(
    "key,relative",
    [
        ("plan_sha256", "PLAN153.json"),
        ("teacher_sha256", "learning153/teachers/tictactoe.json"),
        ("initial_sha256", "init.bin"),
    ],
)
def test_fit_rejects_wrong_or_changed_learning_provenance(
    tmp_path, monkeypatch, key, relative
):
    model = make_model(tmp_path / "R.bin")
    monkeypatch.setattr(x, "model_path", lambda lane: model)
    monkeypatch.setattr(x, "D", tmp_path)
    monkeypatch.setattr(x, "RUN", tmp_path)
    sources = {
        "plan_sha256": tmp_path / "PLAN153.json",
        "teacher_sha256": tmp_path / "learning153/teachers/tictactoe.json",
        "initial_sha256": tmp_path / "init.bin",
    }
    for name, path in sources.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("unit fixture for " + name).encode())
    fit = dict(
        lane="tictactoe",
        seed=1535101,
        arm="R",
        status="completed",
        updates=48,
        final_sha256=x.sha(model),
        **{name: x.sha(path) for name, path in sources.items()},
    )
    receipt = model.with_suffix(".fit.json")
    receipt.write_text(json.dumps(fit))
    bound = x.check_fit("tictactoe")
    assert bound["provenance"][key] == dict(
        path=str(tmp_path / relative), sha256=fit[key]
    )
    wrong = dict(fit, **{key: "f" * 64})
    receipt.write_text(json.dumps(wrong))
    with pytest.raises(x.RuleError, match="provenance"):
        x.check_fit("tictactoe")
    receipt.write_text(json.dumps(fit))
    sources[key].write_bytes(b"changed after fitting")
    with pytest.raises(x.RuleError, match="provenance"):
        x.check_fit("tictactoe")


def test_no_external_attempt_before_explicit_c06_release(tmp_path, monkeypatch):
    monkeypatch.setattr(x, "RELEASE", tmp_path / "absent-release.json")
    monkeypatch.setattr(
        x, "prepare", lambda: pytest.fail("prepare must not be reached")
    )
    with pytest.raises(x.RuleError, match="release missing"):
        x.run()
    x.RELEASE.write_text(json.dumps(dict(external_games=False, scientific_data=True)))
    with pytest.raises(x.RuleError, match="not granted"):
        x.run()


def test_inherited152_source_and_contract_remain_independent():
    before = x.sha(x.HELPER_PATH)
    original = x.load_protocols()
    assert original.Native is not x.Native
    assert original.ARM_SEMANTICS == {
        "baseline": "baseline_PUCT152_history_exact",
        "adaptive": "adaptive152_eager_structural",
    }
    assert "learning152" in str(original.model_path("tictactoe"))
    assert x.protocols.model_path("tictactoe").name == "R.bin"
    assert x.protocols.Native is x.Native
    assert x.protocols.GTP.adjudicate is not None
    assert x.sha(x.HELPER_PATH) == before


@pytest.mark.parametrize(
    "status",
    [
        "CENSORED_PLY",
        "CENSORED_WALL",
        "EXECUTION_FAILED",
        "RULE_INCOMPATIBLE",
        "BLOCKED_MODEL",
        "BLOCKED_ROUTE",
        "NATIVE_JAPANESE_CYCLE_VOID",
    ],
)
def test_failure_censor_and_void_remain_unscored(status):
    row = dict(status=status, native_wdl=None)
    x.validate_outcome(row)
    tally = x.protocols.tally([row])
    assert (tally["W"], tally["D"], tally["L"], tally["unscored"]) == (0, 0, 0, 1)
    for outcome in (-1, 0, 1):
        with pytest.raises(x.RuleError):
            x.validate_outcome(dict(row, native_wdl=outcome))


def test_gnu_adjudication_and_process_exits_are_required_for_score():
    row = dict(
        status="TERMINAL_GNU_ADJUDICATED",
        native_wdl=1,
        native_exitcode=0,
        cell=dict(engine="GNU Go"),
        external_exitcode=0,
        adjudication=dict(board_agreement=True),
    )
    x.validate_outcome(row)
    row["adjudication"]["board_agreement"] = False
    with pytest.raises(x.RuleError):
        x.validate_outcome(row)
    row["adjudication"]["board_agreement"] = True
    row["external_exitcode"] = -9
    with pytest.raises(x.RuleError):
        x.validate_outcome(row)


def test_policy_only_route_does_not_count_as_opponent_search():
    row = dict(
        cell={"panel": "specialist"},
        native_wdl=1,
        external_search_count=0,
        moves=[dict(native_turn=False, receipt={"physical_nn_rows": 1})],
    )
    x.protocols.finalize_counts(row)
    assert row["external_nn_rows"] == 1
    assert row["zero_opponent_search_win"] is None
    assert row["win_after_opponent_search"] is None


def test_resume_requires_exact_source_cell_binary_model_and_null_failure(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(x, "OUT", tmp_path)
    x.write_once(tmp_path / "PLAN.json", {"test": "plan"})
    x.write_once(tmp_path / "BINDINGS.json", {"test": "bindings"})
    monkeypatch.setattr(x, "source_binding", lambda plan: {"sha": "source"})
    cell = x.cells()[0]
    plan = {"locks": {str(x.BIN): "binary"}}
    binding = {"models": {cell["lane"]: {"sha256": "model"}}}
    row = dict(
        cell=cell,
        plan_sha256=x.sha(tmp_path / "PLAN.json"),
        binding_sha256=x.sha(tmp_path / "BINDINGS.json"),
        source_binding={"sha": "source"},
        binary_sha256="binary",
        model_sha256="model",
        status="EXECUTION_FAILED",
        native_wdl=None,
    )
    x.validate_resume(row, cell, plan, binding)
    for key, value in (
        ("model_sha256", "other"),
        ("binary_sha256", "other"),
        ("binding_sha256", "other"),
        ("source_binding", {}),
        ("status", "RUNNING"),
        ("native_wdl", -1),
    ):
        with pytest.raises(x.RuleError):
            x.validate_resume(dict(row, **{key: value}), cell, plan, binding)
    receipt = tmp_path / "receipt.json"
    x.write_once(receipt, row)
    before = receipt.read_bytes()
    with pytest.raises(RuntimeError):
        x.write_once(receipt, dict(row, native_wdl=-1))
    assert receipt.read_bytes() == before


def test_unknown_physical_work_stays_unknown_on_missing_reply():
    operations = [{"cmd": "search", "receipt": {"search": {"evaluator_calls": 16}}}]
    row = x.protocols.count_answered_evaluations(operations, {"cmd": "search"})
    assert row["answered_physical_evaluator_calls"] == 16
    assert row["physical_evaluator_calls_unknown"] is True
    assert row["complete_physical_evaluator_calls"] is None


def test_asset_variants_are_preserved_without_inventing_execution(
    tmp_path, monkeypatch
):
    model = make_model(tmp_path / "model.bin")
    assets = {
        name: {"path": str(model), "sha256": x.sha(model)}
        for name in ("NN7_41", "NN7_101", "NN7_211", "NN7_X1", "x1_model")
    }
    monkeypatch.setattr(x.protocols, "ENG", assets)
    inventory = x.asset_inventory()
    assert inventory["new_games"] == inventory["new_inferences"] == 0
    assert all(r["matches_inherited"] for r in inventory["assets"].values())
    assert all(
        inventory["assets"][name]["selection"] == "available_unselected_model_variant"
        for name in ("NN7_41", "NN7_101", "NN7_211")
    )
    assert inventory["assets"]["x1_model"]["independent_engine"] is False


@pytest.mark.parametrize("engine", sorted(x.SPAWNED_OPPONENTS))
@pytest.mark.parametrize(
    "exit_fields",
    [
        {},
        {"external_exitcode": None},
        {"external_exitcode": 0, "external_close_error": "close exception"},
    ],
)
def test_close_failure_or_missing_opponent_exit_cannot_become_a_win(
    tmp_path, engine, exit_fields
):
    record = dict(
        schema="quartz_origin152_external_game_v1",
        status="TERMINAL_NATIVE",
        native_wdl=1,
        cell=dict(
            engine=engine, panel="specialist" if engine.endswith("_policy") else "core"
        ),
        native_exitcode=0,
        external_search_count=1,
        moves=[],
        **exit_fields,
    )
    x.protocols.finalize_counts(record)
    with pytest.raises(x.RuleError):
        x.validate_outcome(record)
    path = tmp_path / "close_failure.json"
    x.adapter_write_once(path, record)
    durable = x.read(path)
    for value in (record, durable):
        assert value["status"] == "EXECUTION_FAILED"
        assert value["native_wdl"] is None
        assert value["preclose_status"] == "TERMINAL_NATIVE"
        assert value["preclose_wdl"] == 1
        assert value["classification"] == "ambiguous_process_exit"
        assert not value["zero_external_move_win"]
        assert not value["win_after_opponent_search"]
        x.validate_outcome(value)
    tally = x.protocols.tally([durable])
    assert (tally["W"], tally["L"], tally["D"], tally["unscored"]) == (0, 0, 0, 1)


@pytest.mark.parametrize(
    "native_fields",
    [
        {"native_exitcode": None},
        {"native_exitcode": -9},
        {"native_exitcode": 0, "native_close_error": "close exception"},
    ],
)
def test_native_close_failure_or_missing_exit_cannot_become_a_score(
    tmp_path, native_fields
):
    row = dict(
        schema="quartz_origin152_external_game_v1",
        status="TERMINAL_NATIVE",
        native_wdl=-1,
        cell=dict(engine="OpenSpiel", panel="core"),
        moves=[],
        external_search_count=0,
        **native_fields,
    )
    x.adapter_write_once(tmp_path / "native_failure.json", row)
    assert row["native_wdl"] is None
    assert row["preclose_wdl"] == -1
    assert row["classification"] == "ambiguous_process_exit"
    assert x.read(tmp_path / "native_failure.json")["native_wdl"] is None


@pytest.mark.parametrize("engine", ["Pons", "OpenSpiel"])
def test_nonpersistent_opponent_may_have_no_exit_receipt(tmp_path, engine):
    row = dict(
        schema="quartz_origin152_external_game_v1",
        status="TERMINAL_NATIVE",
        native_wdl=0,
        native_exitcode=0,
        cell=dict(engine=engine, panel="core"),
        moves=[],
        external_search_count=1,
    )
    x.adapter_write_once(tmp_path / "allowed.json", row)
    assert row["status"] == "TERMINAL_NATIVE" and row["native_wdl"] == 0
    x.validate_outcome(x.read(tmp_path / "allowed.json"))
