"""Focused155 contract tests: no engine game or scientific search is executed."""

import copy, json, struct, types
from pathlib import Path
import pytest
import external155 as e


def fnv(raw):
    value = 0xCBF29CE484222325
    for byte in raw:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def typed(state, move_id=None):
    found = [x for x in state["legal"] if x["move_id"] == move_id]
    if len(found) != 1:
        raise e.RuleError("typed mismatch")
    return found[0]


@pytest.fixture
def context(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    gate = run / "gate155/GATE155.json"
    gate.parent.mkdir()
    gate.write_text("{}")
    model = run / "model.bin"
    model.write_bytes(b"QZ139MLP" + struct.pack("<III", 256, 32, 2) + b"weights")
    monkeypatch.setattr(e, "RUN", run)
    monkeypatch.setattr(
        e,
        "protocols",
        types.SimpleNamespace(fnv_bytes=fnv, typed=typed, finalize_counts=lambda r: r),
    )
    monkeypatch.setattr(
        e, "driver", types.SimpleNamespace(cpu_budget=lambda lane, cap: 100)
    )
    legal = [
        dict(move_id=0, policy_idx=0, wire="a1"),
        dict(move_id=1, policy_idx=1, wire="b1"),
    ]
    state = dict(lane="tictactoe", terminal=False, n_actions=2, legal=legal)
    fp = e.fingerprint(model)
    sr = dict(
        arm="cpu_fresh155",
        arm_semantics=e.ARM_SEMANTICS["cpu_fresh155"],
        requested_iters=4096,
        physical_cap=4096,
        logical_limit=256,
        cpu_budget_ns=100,
        iterations=3,
        physical_budget_used=4,
        evaluator_calls=4,
        root_evaluator_calls=1,
        iteration_evaluator_calls=3,
        root_visits=3,
        work_tokens_used=3,
        revalidation_forwards=0,
        n_actions=2,
        memory={
            k: 0
            for k in (
                "initial_live_visits",
                "initial_live_w",
                "initial_live_m2",
                "historical_visits_imported",
                "stale_evaluator_hits",
            )
        },
        cpu_used_at_stop_ns=105,
        cpu_clock="CLOCK_PROCESS_CPUTIME_ID",
        cpu_condition_met=True,
        physical_condition_met=False,
        logical_condition_met=False,
        stop_reason="cpu_budget_exhausted",
        cpu_threshold_overrun_ns=5,
        final_completed_quantum_cpu_ns=10,
        max_completed_quantum_cpu_ns=20,
        post_stop_cpu_ns=3,
        initialization_cpu_ns=15,
        cpu_exhausted_before_simulation=False,
        model_path=str(model),
        model_digest=fp["fnv1a64"],
        model_bytes=fp["bytes"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
        chosen=legal[0],
        policy=[dict(visits=2, prob=2 / 3), dict(visits=1, prob=1 / 3)],
        memory_admit=False,
        gate_decision=None,
    )
    sr["memory"]["memory_admit"] = False
    sr["controller155"] = dict(
        controller_query_index=0,
        controller_next_query_index=1,
        controller_applicable=False,
        header_cpu_ns=0,
        gate_artifact_load_cpu_ns=0,
        gate_inference_cpu_ns=0,
        memory_admit=False,
        raw_header=None,
        feature_vector_before_blinding=None,
        feature_vector_used=None,
        learned_score_ms=None,
        learned_memory_admit=None,
        gate_artifact_digest=None,
    )
    return run, model, state, sr


def test_fresh_cpu_quantum_contract(context):
    _, model, state, sr = context
    e.validate_search(sr, state, "cpu_fresh155", model)


def test_root_only_cpu_exhaustion_is_valid(context):
    _, model, state, sr = context
    sr.update(
        iterations=0,
        root_visits=0,
        work_tokens_used=0,
        physical_budget_used=1,
        evaluator_calls=1,
        iteration_evaluator_calls=0,
        stop_reason="cpu_budget_root_minimum",
        cpu_exhausted_before_simulation=True,
        final_completed_quantum_cpu_ns=0,
        max_completed_quantum_cpu_ns=0,
    )
    sr["policy"] = [dict(visits=0, prob=0.5), dict(visits=0, prob=0.5)]
    e.validate_search(sr, state, "cpu_fresh155", model)


@pytest.mark.parametrize(
    "key,value",
    [
        ("stop_reason", "logical_safety_cap"),
        ("cpu_used_at_stop_ns", 99),
        ("physical_budget_used", 3),
        ("requested_iters", 16),
        ("logical_limit", 32),
        ("iterations", 257),
        ("cpu_threshold_overrun_ns", 6),
        ("cpu_clock", "wall_clock"),
        ("model_digest", 0),
        ("memory_admit", True),
    ],
)
def test_bad_cpu_contract_rejected(context, key, value):
    _, model, state, sr = context
    sr[key] = value
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_fresh155", model)


def test_typed_descriptor_not_just_move_id(context):
    _, model, state, sr = context
    sr["chosen"] = dict(sr["chosen"], wire="wrong")
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_fresh155", model)


def test_policy_mass(context):
    _, model, state, sr = context
    sr["policy"][0]["prob"] = 0.9
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_fresh155", model)


def paid(context, score=2.0, ordinal=1):
    run, model, state, sr = context
    raw = (run / "gate155/GATE155.json").read_bytes()
    learned = score > 0
    due = ordinal % 16 == 0
    admit = learned or due
    gate = dict(
        memory_admit=admit,
        gate_sha256=e.sha(run / "gate155/GATE155.json"),
        gate_artifact_digest=fnv(raw),
        gate_artifact_digest_kind="fnv1a64_noncryptographic_bytes_index",
        gate_artifact_bytes=len(raw),
        header_cpu_ns=17,
        gate_artifact_load_cpu_ns=4,
        gate_inference_cpu_ns=10,
        learned_score_ms=score,
        learned_memory_admit=learned,
        controller_query_index=ordinal,
        controller_next_query_index=ordinal + 1,
        controller_applicable=True,
        revival_due=due,
        revival_selected=due and not learned,
        routing_override="none",
        feature_schema="quartz_memory_header155_v1",
        raw_header=dict(
            n_actions=state["n_actions"],
            logical_limit=256,
            physical_cap=4096,
            cpu_budget_ns=100,
        ),
        feature_vector_before_blinding=[0.0] * 12,
        feature_vector_used=[0.0] * 12,
    )
    sr.update(
        arm="cpu_gate155",
        arm_semantics=e.ARM_SEMANTICS["cpu_gate155"],
        memory_admit=admit,
        gate_decision=gate,
        controller155=gate,
    )
    sr["memory"]["memory_admit"] = admit
    return run, model, state, sr


def test_gate_decision_bound_and_paid(context):
    run, model, state, sr = paid(context)
    e.validate_search(sr, state, "cpu_gate155", model)
    sr["gate_decision"]["gate_sha256"] = "0" * 64
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_gate155", model)


@pytest.mark.parametrize(
    "score,ordinal,admit",
    [
        (1.0, 0, True),
        (-1.0, 0, True),
        (-1.0, 1, False),
        (-1.0, 16, True),
        (0.0, 17, False),
    ],
)
def test_periodic_gate_is_separate_from_raw_decision(context, score, ordinal, admit):
    _, model, state, sr = paid(context, score, ordinal)
    assert sr["memory_admit"] is admit
    e.validate_search(sr, state, "cpu_gate155", model)


@pytest.mark.parametrize(
    "field,value",
    [
        ("controller_next_query_index", 9),
        ("controller_applicable", False),
        ("gate_artifact_digest", "bad"),
        ("gate_artifact_bytes", 999),
        ("gate_artifact_digest_kind", "sha256"),
        ("header_cpu_ns", -1),
        ("learned_score_ms", float("nan")),
        ("learned_memory_admit", False),
        ("revival_due", True),
        ("revival_selected", True),
        ("routing_override", "forced_memory"),
        ("feature_schema", "old"),
        ("feature_vector_used", [0.0] * 11),
        ("feature_vector_used", [17.0] * 12),
        (
            "raw_header",
            dict(n_actions=2, logical_limit=256, physical_cap=4096, cpu_budget_ns=101),
        ),
    ],
)
def test_fused_causal_contract_corruption_rejected(context, field, value):
    _, model, state, sr = paid(context)
    sr["controller155"][field] = value
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_gate155", model)


def test_bare_fresh_cannot_pay_hidden_gate_tax(context):
    _, model, state, sr = context
    sr["controller155"]["header_cpu_ns"] = 1
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_fresh155", model)


def test_terminal_has_ordinal_but_no_gate_or_memory_action(context):
    _, model, state, sr = context
    state["terminal"] = True
    sr.update(
        iterations=0,
        root_visits=0,
        work_tokens_used=0,
        physical_budget_used=0,
        evaluator_calls=0,
        root_evaluator_calls=0,
        iteration_evaluator_calls=0,
        stop_reason="native_terminal",
        chosen=None,
        policy=[],
        memory_admit=None,
    )
    sr["controller155"]["memory_admit"] = None
    e.validate_search(sr, state, "cpu_fresh155", model)
    sr["controller155"]["memory_admit"] = False
    with pytest.raises(e.RuleError):
        e.validate_search(sr, state, "cpu_fresh155", model)


def scored(engine="MoHex"):
    return dict(
        cell=dict(engine=engine, panel="core", own_first=True),
        status="TERMINAL_NATIVE",
        native_wdl=1,
        moves=[],
        native_exitcode=0,
        external_exitcode=0,
        native_player_sign=1,
        final_native_state=dict(
            terminal=True, outcome_first=1, current_player=-1, metadata={}
        ),
    )


@pytest.mark.parametrize("engine", sorted(e.SPAWNED_OPPONENTS))
def test_missing_opponent_exit_cannot_win(context, engine):
    row = scored(engine)
    row.pop("external_exitcode")
    e.enforce_process_exits(row)
    assert (
        row["native_wdl"] is None
        and row["status"] == "EXECUTION_FAILED"
        and row["preclose_wdl"] == 1
    )


@pytest.mark.parametrize("key", ["native_close_error", "external_close_error"])
def test_close_exception_cannot_win(context, key):
    row = scored()
    row[key] = "test close exception"
    e.enforce_process_exits(row)
    assert (
        row["classification"] == "ambiguous_process_exit" and row["native_wdl"] is None
    )


@pytest.mark.parametrize("engine", ["OpenSpiel", "Pons"])
def test_inprocess_or_per_query_exit_scope(context, engine):
    row = scored(engine)
    row["external_exitcode"] = None
    e.validate_outcome(row)


def test_gnu_score_requires_board_agreement(context):
    row = scored("GNU Go")
    row["status"] = "TERMINAL_GNU_ADJUDICATED"
    with pytest.raises(e.RuleError):
        e.validate_outcome(row)


def test_failed_score_is_rejected(context):
    row = scored()
    row["status"] = "EXECUTION_FAILED"
    with pytest.raises(e.RuleError):
        e.validate_outcome(row)


@pytest.mark.parametrize(
    "mutation",
    [
        "not_terminal",
        "wrong_native_perspective",
        "wrong_color",
        "void",
        "bad_resignation",
    ],
)
def test_scored_outcome_source_parity(context, mutation):
    row = scored()
    if mutation == "not_terminal":
        row["final_native_state"]["terminal"] = False
    elif mutation == "wrong_native_perspective":
        row["final_native_state"]["outcome_first"] = -1
    elif mutation == "wrong_color":
        row["cell"]["own_first"] = False
    elif mutation == "void":
        row["final_native_state"]["metadata"]["japanese_cycle_void"] = True
    else:
        row.update(status="EXTERNAL_RESIGNATION", resignation_player=1)
    with pytest.raises(e.RuleError):
        e.validate_outcome(row)


def test_gnu_distinct_adjudication_is_preserved(context):
    row = scored("GNU Go")
    row.update(
        status="TERMINAL_GNU_ADJUDICATED",
        native_wdl=-1,
        native_raw_wdl=1,
        score_disagreement=True,
        adjudication=dict(outcome_first=-1, board_agreement=True),
    )
    e.validate_outcome(row)
    row["native_wdl"] = 1
    with pytest.raises(e.RuleError):
        e.validate_outcome(row)


def test_openspiel_and_resignation_sources(context):
    row = scored("OpenSpiel")
    row.update(
        status="TERMINAL_NATIVE_AND_OPENSPIEL",
        referee=dict(
            terminal=True, returns=[1, -1], full_transcript_legal_player_agreed=True
        ),
    )
    e.validate_outcome(row)
    row["referee"]["returns"] = [-1, 1]
    with pytest.raises(e.RuleError):
        e.validate_outcome(row)
    row = scored()
    row.update(status="EXTERNAL_RESIGNATION", resignation_player=-1)
    row["final_native_state"]["terminal"] = False
    e.validate_outcome(row)


@pytest.fixture
def fitted(context, tmp_path, monkeypatch):
    run, model, state, sr = context
    lane = "tictactoe"
    dest = run / "frozen_models" / f"{lane}.bin"
    dest.parent.mkdir()
    dest.write_bytes(model.read_bytes())
    proof = run / "frozen_provenance154" / lane
    proof.mkdir(parents=True)
    for name in ("init.bin", "teachers.json"):
        (proof / name).write_text(name)
    plan = run / "frozen_provenance154/PLAN154.json"
    plan.write_text("{}")
    fit = dict(
        status="completed",
        updates=48,
        lane=lane,
        seed=1545101,
        arm="F",
        final_sha256=e.sha(dest),
        initial_sha256=e.sha(proof / "init.bin"),
        teacher_sha256=e.sha(proof / "teachers.json"),
        plan_sha256=e.sha(plan),
        model_path="/historical/F.bin",
    )
    receipt = proof / "F.fit.json"
    e.save(receipt, fit)

    def record(path):
        return dict(path=str(path), sha256=e.sha(path), bytes=path.stat().st_size)

    entry = dict(
        F={**record(dest), "source": "/historical/F.bin"},
        provenance={
            name: record(proof / name)
            for name in ("F.fit.json", "init.bin", "teachers.json")
        },
    )
    manifest = tmp_path / "FROZEN_MODELS155.json"
    e.save(manifest, dict(lanes={lane: entry}, plan=record(plan)))
    monkeypatch.setattr(e, "MODEL_MANIFEST", manifest)
    monkeypatch.setattr(e.driver, "frozen_model", lambda lane: dest, raising=False)
    return receipt, manifest, fit


def test_fit_provenance_bound(fitted):
    assert e.check_fit("tictactoe")["historical_fit_only"] is True


@pytest.mark.parametrize("field", ["plan_sha256", "teacher_sha256", "initial_sha256"])
def test_other_plan_teacher_or_init_rejected(fitted, field):
    receipt, manifest, fit = fitted
    fit[field] = "0" * 64
    e.save(receipt, fit)
    m = e.read(manifest)
    m["lanes"]["tictactoe"]["provenance"]["F.fit.json"]["sha256"] = e.sha(receipt)
    e.save(manifest, m)
    with pytest.raises(e.RuleError, match="provenance"):
        e.check_fit("tictactoe")


def test_native_adapter_preserves_shared_operations_and_lifetime(
    context, monkeypatch, tmp_path
):
    run, model, state, sr = context

    class Inner:
        def __init__(self, log):
            self.log = Path(log)
            self.p = types.SimpleNamespace(pid=42, returncode=None)
            self.peak_rss_kib = 12
            self.state = state
            self.pending = None
            self.operations = []

        def search(self, *a, **kw):
            assert kw["iters"] == 16 and kw["resource"] == "cpu"
            self.operations.append(
                dict(
                    request=dict(cmd="search"),
                    response=dict(ok=True, search=sr),
                    client_wall_ns=4,
                    client_cpu_ns=2,
                )
            )
            return sr

        def close(self):
            self.operations.append(
                dict(
                    request=dict(cmd="close"),
                    response=dict(ok=True),
                    client_wall_ns=1,
                    client_cpu_ns=1,
                )
            )
            self.p.returncode = 0
            return dict(exit_code=0, cpu_ns=23, peak_rss_kib=13)

    monkeypatch.setattr(e.driver, "Native", Inner, raising=False)
    n = e.Native(tmp_path / "native.jsonl")
    n.search("cpu_fresh155", model, 1, 9)
    operations = n.operations
    n.close()
    assert [q["cmd"] for q in operations] == ["search", "close"]
    assert n.p.p.returncode == 0 and n.p.maxrss_kib == 13 and n.life["cpu_ns"] == 23


def test_receipt_write_once_preserves_previous_failure(tmp_path):
    path = tmp_path / "receipt.json"
    e.write_once(path, dict(status="FAILED"))
    with pytest.raises(RuntimeError):
        e.write_once(path, dict(status="SUCCESS"))
    assert e.read(path) == dict(status="FAILED")
