"""Source-only contract tests; fixtures are not executed engine/model artifacts."""

import ast, copy, json, struct, types
from pathlib import Path
import external156 as e

PARENT = Path(__file__).resolve().parents[2] / "origin155_build/external_agent"
BASE = "33dab1ff1a06b162fdb64c5401159fb22ff58026"


def fnv(raw):
    value = 14695981039346656037
    for byte in raw:
        value = (value ^ byte) * 1099511628211 & 18446744073709551615
    return f"{value:016x}"


def typed(state, move_id=None):
    found = [x for x in state["legal"] if x["move_id"] == move_id]
    if len(found) != 1:
        raise e.RuleError("typed mismatch")
    return found[0]


def make_context(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    gates = run / "gate156"
    gates.mkdir()
    (gates / "GATE156.json").write_text('{"test_only":"static"}')
    (gates / "TRACE156.json").write_text('{"test_only":"trace"}')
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
    state = dict(
        ok=True,
        lane="tictactoe",
        terminal=False,
        n_actions=2,
        legal=legal,
        session_id=7,
        state_version=0,
    )
    return (run, model, state)


def search(
    context,
    arm="cpu_gate156",
    score=2.0,
    ordinal=0,
    trace=(0.0, 0.0),
    event=0,
    terminal=False,
):
    run, model, state = context
    fp = e.fingerprint(model)
    state = copy.deepcopy(state)
    state["terminal"] = terminal
    sr = dict(
        arm=arm,
        arm_semantics=e.ARM_SEMANTICS[arm],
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
        chosen=state["legal"][0],
        model_load_policy="bound_immutable_snapshot156",
        model_load_cpu_ns=0,
        model_load_wall_ns=0,
        policy=[dict(visits=2, prob=2 / 3), dict(visits=1, prob=1 / 3)],
    )
    traced = arm == "cpu_trace156"
    raw = e.gate_artifact(arm).read_bytes()
    features = [0.0] * 12
    features[4], features[5], features[7], features[9] = (1.0, 2.0, 3.0, -1.0)
    if traced:
        features += list(trace)
    proposed = list(trace)
    if traced and (not terminal):
        for k, ((i, j), lam) in enumerate(zip(((4, 5), (7, 9)), (0.5, 0.9))):
            proposed[k] = lam * trace[k] + (1 - lam) * (
                features[i] / (1 + abs(features[i]))
            ) * (features[j] / (1 + abs(features[j])))
    learned = score > 0
    due = ordinal % 16 == 0
    admit = learned or due
    ctl = dict(
        memory_admit=admit,
        gate_sha256=e.sha(e.gate_artifact(arm)),
        gate_artifact_digest=fnv(raw),
        gate_artifact_digest_kind="fnv1a64_noncryptographic_bytes_index",
        gate_artifact_bytes=len(raw),
        header_cpu_ns=17,
        gate_artifact_load_cpu_ns=0,
        gate_inference_cpu_ns=10,
        learned_score_ms=score,
        learned_memory_admit=learned,
        controller_query_index=ordinal,
        controller_next_query_index=ordinal + 1,
        controller_applicable=True,
        revival_due=due,
        revival_period=16,
        revival_phase=0,
        revival_selected=due and (not learned),
        routing_override="none",
        feature_schema=e.gate_schemas(arm)[1],
        raw_header=dict(
            n_actions=state["n_actions"],
            logical_limit=256,
            physical_cap=4096,
            cpu_budget_ns=100,
        ),
        feature_vector_before_blinding=features.copy(),
        feature_vector_used=features.copy(),
        binding_id=1,
        binding_scope="model_gate",
        model_bound=True,
        gate_bound=True,
        trace_before=list(trace),
        trace_proposed=proposed,
        trace_after=proposed.copy(),
        trace_event_index=event,
        trace_next_event_index=event + int(traced and (not terminal)),
        trace_updated=traced and (not terminal),
        diagnostic_timers_nested_not_additive=True,
        original_clock_start_retained=True,
        terminal_has_no_admission=terminal,
    )
    if terminal:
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
            model_load_policy="skipped_terminal",
        )
        for key in (
            "memory_admit",
            "raw_header",
            "feature_vector_before_blinding",
            "feature_vector_used",
            "learned_score_ms",
            "learned_memory_admit",
            "gate_artifact_digest",
            "gate_artifact_digest_kind",
            "binding_id",
            "binding_scope",
        ):
            ctl[key] = None
        ctl.update(
            controller_applicable=False,
            header_cpu_ns=0,
            gate_artifact_load_cpu_ns=0,
            gate_inference_cpu_ns=0,
            gate_artifact_bytes=0,
            model_bound=False,
            gate_bound=False,
            routing_override="terminal",
            revival_selected=False,
        )
    sr.update(
        memory_admit=ctl["memory_admit"],
        controller156=ctl,
        gate_decision=None if terminal else ctl,
    )
    sr["memory"]["memory_admit"] = ctl["memory_admit"]
    return (state, sr)


def bind(context, arm="cpu_gate156", ordinal=0):
    _, model, _ = context
    fp = e.fingerprint(model)
    p = e.gate_artifact(arm)
    raw = p.read_bytes()
    schema, feature, _ = e.gate_schemas(arm)
    return dict(
        ok=True,
        binding_id=1,
        binding156=dict(
            binding_id=1,
            schema="quartz_binding156_v1",
            status="bound",
            scope="model_gate",
            model_bound=True,
            gate_bound=True,
            query_index156=ordinal,
            trace_event_index=0,
            trace_state=[0.0, 0.0],
            trace_reset=True,
            replaced_binding_id=None,
            model_source_path=str(model),
            model_bytes=fp["bytes"],
            model_digest=fp["fnv1a64"],
            model_digest_kind="fnv1a64_noncryptographic_bytes_index",
            gate_source_path=str(p),
            gate_artifact_bytes=len(raw),
            gate_artifact_digest=fnv(raw),
            gate_artifact_digest_kind="fnv1a64_noncryptographic_bytes_index",
            gate_schema=schema,
            gate_feature_schema=feature,
            bound_source_bytes=fp["bytes"] + len(raw),
            bound_numeric_parameter_bytes=fp["bytes"] - 20 + 113 * 8,
            binding_process_cpu_ns=21,
            binding_wall_ns=24,
        ),
    )


def op(cmd, receipt, **request):
    return dict(cmd=cmd, request=dict(cmd=cmd, **request), receipt=receipt)


def session(context):
    arm = "cpu_trace156"
    audit = e.SessionAudit(arm, context[1])
    state, sr = search(context, arm)
    audit.consume(op("open", state))
    audit.consume(op("bind156", bind(context, arm)))
    audit.consume(op("search", dict(ok=True, search=sr), binding_id=1))
    next_state = copy.deepcopy(state)
    next_state["state_version"] = 1
    audit.consume(op("step", next_state))
    ctl = sr["controller156"]
    _, second = search(context, arm, ordinal=1, trace=ctl["trace_after"], event=1)
    return (audit, second)


def make_fitted(context, tmp_path, monkeypatch):
    run, model, _ = context
    lane = "tictactoe"
    f = run / "frozen_models" / f"{lane}.bin"
    f.parent.mkdir()
    f.write_bytes(model.read_bytes())
    d = run / "epoch_models" / f"{lane}.bin"
    d.parent.mkdir()
    d.write_bytes(model.read_bytes() + b"D")
    proof = run / "frozen_provenance155" / lane
    proof.mkdir(parents=True)
    for name in ("init.bin", "teachers.json"):
        (proof / name).write_text(name)
    plan = run / "frozen_provenance155/PLAN155.json"
    plan.write_text("{}")

    def record(path):
        return dict(path=str(path), sha256=e.sha(path), bytes=path.stat().st_size)

    for label, dest in (("F", f), ("D", d)):
        fit = dict(
            status="completed",
            updates=48,
            lane=lane,
            seed=1555101,
            arm=label,
            final_sha256=e.sha(dest),
            initial_sha256=e.sha(proof / "init.bin"),
            teacher_sha256=e.sha(proof / "teachers.json"),
            plan_sha256=e.sha(plan),
            model_path="/historical/" + label + ".bin",
        )
        e.save(proof / (label + ".fit.json"), fit)
    entry = dict(
        F={**record(f), "source": "/historical/F.bin"},
        epoch_D={**record(d), "source": "/historical/D.bin"},
        provenance={
            name: record(proof / name)
            for name in ("F.fit.json", "D.fit.json", "init.bin", "teachers.json")
        },
    )
    manifest = tmp_path / "FROZEN_MODELS156.json"
    e.save(
        manifest,
        dict(
            schema="origin156_frozen155_models/v1",
            parent=BASE,
            lanes={lane: entry},
            plan=record(plan),
        ),
    )
    monkeypatch.setattr(e, "MODEL_MANIFEST", manifest)
    monkeypatch.setattr(e.driver, "frozen_model", lambda lane: f, raising=False)
    return (proof, manifest)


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


import unittest
from contextlib import contextmanager, ExitStack
from tempfile import TemporaryDirectory
from unittest import mock


class PatchSet:
    def __init__(self, stack):
        self.stack = stack

    def setattr(self, target, name, value, raising=True):
        return self.stack.enter_context(
            mock.patch.object(target, name, value, create=not raising)
        )


class External156Tests(unittest.TestCase):
    @contextmanager
    def case(self):
        with (
            TemporaryDirectory(prefix="quartz156_external_test_") as directory,
            ExitStack() as stack,
        ):
            tmp_path = Path(directory)
            patches = PatchSet(stack)
            yield types.SimpleNamespace(
                tmp_path=tmp_path,
                monkeypatch=patches,
                context=make_context(tmp_path, patches),
            )

    def test_paid_bound_cpu_quantum_contract(self):
        for arm in e.ARM_SEMANTICS:
            with self.subTest(arm=arm):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context, arm)
                    e.validate_search(sr, state, arm, context[1])
                    assert (
                        e.validate_binding(
                            bind(context, arm), state, arm, context[1], 0
                        )
                        == 1
                    )

    def test_root_only_cpu_exhaustion_is_valid(self):
        for arm in e.ARM_SEMANTICS:
            with self.subTest(arm=arm):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context, arm)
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
                    e.validate_search(sr, state, arm, context[1])

    def test_bad_cpu_or_bound_model_contract_rejected(self):
        for key, value in [
            ("stop_reason", "logical_safety_cap"),
            ("cpu_used_at_stop_ns", 99),
            ("physical_budget_used", 3),
            ("requested_iters", 16),
            ("logical_limit", 32),
            ("iterations", 257),
            ("cpu_threshold_overrun_ns", 6),
            ("cpu_clock", "wall_clock"),
            ("model_digest", "bad"),
            ("model_load_policy", "read_each_query"),
            ("model_load_cpu_ns", 1),
            ("model_load_wall_ns", 1),
        ]:
            with self.subTest(key=key, value=value):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context)
                    sr[key] = value
                    with self.assertRaises(e.RuleError):
                        e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_typed_descriptor_not_just_move_id(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            state, sr = search(context)
            sr["chosen"] = dict(sr["chosen"], wire="wrong")
            with self.assertRaises(e.RuleError):
                e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_policy_mass(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            state, sr = search(context)
            sr["policy"][0]["prob"] = 0.9
            with self.assertRaises(e.RuleError):
                e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_revival_is_separate_from_raw_learned_decision(self):
        for score, ordinal, admit in [
            (1.0, 0, True),
            (-1.0, 0, True),
            (-1.0, 1, False),
            (-1.0, 16, True),
            (0.0, 17, False),
        ]:
            with self.subTest(score=score, ordinal=ordinal, admit=admit):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context, score=score, ordinal=ordinal)
                    assert sr["memory_admit"] is admit
                    e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_controller_corruption_rejected(self):
        for field, value in [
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
            ("binding_id", 0),
            ("binding_scope", "gate"),
            ("model_bound", False),
            ("gate_bound", False),
            ("gate_artifact_load_cpu_ns", 1),
            ("diagnostic_timers_nested_not_additive", False),
            ("original_clock_start_retained", False),
            (
                "raw_header",
                dict(
                    n_actions=2, logical_limit=256, physical_cap=4096, cpu_budget_ns=101
                ),
            ),
        ]:
            with self.subTest(field=field, value=value):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context, ordinal=1)
                    sr["controller156"][field] = value
                    with self.assertRaises(e.RuleError):
                        e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_trace_causality_and_event_contract(self):
        for field, value in [
            ("trace_before", [0.1, 0.0]),
            ("trace_proposed", [0.0, 0.0]),
            ("trace_after", [0.0, 0.0]),
            ("trace_next_event_index", 0),
            ("trace_updated", False),
            ("trace_event_index", True),
        ]:
            with self.subTest(field=field, value=value):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(context, "cpu_trace156")
                    sr["controller156"][field] = value
                    with self.assertRaises(e.RuleError):
                        e.validate_search(sr, state, "cpu_trace156", context[1])

    def test_static_gate_cannot_advance_trace(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            state, sr = search(context)
            sr["controller156"]["trace_after"] = [0.1, 0.0]
            with self.assertRaises(e.RuleError):
                e.validate_search(sr, state, "cpu_gate156", context[1])

    def test_terminal_keeps_ordinal_but_no_binding_gate_or_trace_work(self):
        for arm in e.ARM_SEMANTICS:
            with self.subTest(arm=arm):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    state, sr = search(
                        context,
                        arm,
                        ordinal=4,
                        trace=(0.2, -0.1),
                        event=3,
                        terminal=True,
                    )
                    e.validate_search(sr, state, arm, context[1])
                    sr["controller156"]["trace_updated"] = True
                    with self.assertRaises(e.RuleError):
                        e.validate_search(sr, state, arm, context[1])

    def test_binding_receipt_rejects_scope_schema_bytes_or_cost_corruption(self):
        for field, value in [
            ("schema", "old"),
            ("scope", "model"),
            ("query_index156", 1),
            ("trace_state", [1.0, 0.0]),
            ("replaced_binding_id", 1),
            ("gate_schema", "old"),
            ("gate_source_path", "/wrong"),
            ("bound_source_bytes", 0),
            ("bound_numeric_parameter_bytes", 0),
            ("binding_process_cpu_ns", -1),
        ]:
            with self.subTest(field=field, value=value):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    response = bind(context)
                    response["binding156"][field] = value
                    with self.assertRaises(e.RuleError):
                        e.validate_binding(
                            response, context[2], "cpu_gate156", context[1], 0
                        )

    def test_one_binding_across_ordinary_steps_preserves_trace(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            audit, second = session(context)
            audit.consume(op("search", dict(ok=True, search=second), binding_id=1))
            assert (audit.bindings, audit.searches, audit.trace_updates) == (1, 2, 2)
            assert audit.trace == second["controller156"]["trace_after"]
            audit.consume(op("search", dict(ok=False, error="fixture")))
            assert (audit.ordinal, audit.trace_index) == (2, 2)

    def test_session_audit_catches_binding_or_temporal_drift(self):
        for failure in [
            "rebind",
            "wrong_binding",
            "request_override",
            "trace_reset",
            "ordinal_skip",
        ]:
            with self.subTest(failure=failure):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    audit, sr = session(context)
                    request = dict(binding_id=1)
                    if failure == "rebind":
                        with self.assertRaises(e.RuleError):
                            audit.consume(
                                op("bind156", bind(context, "cpu_trace156", ordinal=1))
                            )
                        continue
                    if failure == "wrong_binding":
                        request["binding_id"] = 2
                    if failure == "request_override":
                        request["model_path"] = str(context[1])
                    if failure == "trace_reset":
                        _, sr = search(context, "cpu_trace156", ordinal=1, event=0)
                    if failure == "ordinal_skip":
                        _, sr = search(
                            context,
                            "cpu_trace156",
                            ordinal=2,
                            trace=audit.trace,
                            event=1,
                        )
                    with self.assertRaises(e.RuleError):
                        audit.consume(op("search", dict(ok=True, search=sr), **request))

    def test_f_and_epoch_d_fit_provenance_bound(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            fitted = make_fitted(context, tmp_path, monkeypatch)
            result = e.check_fit("tictactoe")
            assert result["historical_fit_only"] is True
            assert result["sha256"] != result["epoch_D_provenance"]["sha256"]

    def test_other_plan_teacher_or_init_rejected(self):
        for label, field in [
            (a, f)
            for a in ("F", "D")
            for f in ("plan_sha256", "teacher_sha256", "initial_sha256")
        ]:
            with self.subTest(label=label, field=field):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    fitted = make_fitted(context, tmp_path, monkeypatch)
                    proof, manifest = fitted
                    receipt = proof / (label + ".fit.json")
                    fit = e.read(receipt)
                    fit[field] = "0" * 64
                    e.save(receipt, fit)
                    m = e.read(manifest)
                    m["lanes"]["tictactoe"]["provenance"][receipt.name].update(
                        sha256=e.sha(receipt), bytes=receipt.stat().st_size
                    )
                    e.save(manifest, m)
                    with self.assertRaisesRegex(e.RuleError, "provenance"):
                        e.check_fit("tictactoe")

    def test_native_wrapper_preserves_one_binding_shared_operations_and_lifetime(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            _, model, state = context
            arm = "cpu_trace156"

            class Inner:
                def __init__(self, log):
                    self.log = Path(log)
                    self.p = types.SimpleNamespace(pid=42, returncode=None)
                    self.peak_rss_kib = 12
                    self.state = None
                    self.pending = None
                    self.operations = []
                    self.count = 0
                    self.trace = [0.0, 0.0]

                def append(self, cmd, response, **request):
                    self.operations.append(
                        dict(
                            request=dict(cmd=cmd, **request),
                            response=response,
                            client_wall_ns=4,
                            client_cpu_ns=2,
                        )
                    )

                def open(self, lane, history, features=False, deadline=None):
                    self.state = copy.deepcopy(state)
                    self.append("open", self.state)
                    return self.state

                def step(self, move_id, deadline=None):
                    self.state = copy.deepcopy(self.state)
                    self.state["state_version"] += 1
                    self.append("step", self.state)
                    return self.state

                def search(self, *a, **kw):
                    assert (
                        kw["iters"] == 16
                        and kw["resource"] == "cpu"
                        and (kw["binding_scope"] == "model_gate")
                    )
                    if self.count == 0:
                        self.append("bind156", bind(context, arm))
                    _, sr = search(
                        context,
                        arm,
                        ordinal=self.count,
                        trace=self.trace,
                        event=self.count,
                    )
                    self.append("search", dict(ok=True, search=sr), binding_id=1)
                    self.trace = sr["controller156"]["trace_after"]
                    self.count += 1
                    return sr

                def close(self):
                    self.append("close", dict(ok=True))
                    self.p.returncode = 0
                    return dict(exit_code=0, cpu_ns=23, peak_rss_kib=13)

            monkeypatch.setattr(e.driver, "Native", Inner, raising=False)
            n = e.Native(tmp_path / "native.jsonl")
            n.open("tictactoe", [], 9)
            n.search(arm, model, 1, 9)
            operations = n.operations
            n.step(0, 9)
            n.search(arm, model, 2, 9)
            n.close()
            assert [q["cmd"] for q in operations] == [
                "open",
                "bind156",
                "search",
                "step",
                "search",
                "close",
            ]
            assert (
                n.p.p.returncode == 0
                and n.p.maxrss_kib == 13
                and (n.life["cpu_ns"] == 23)
            )
            assert (n._audit.bindings, n._audit.trace_updates) == (1, 2)

    def test_design_cartesian_and_exact_parent_budgets(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            here = Path(__file__).resolve().parent
            tree = ast.parse(
                (here.parents[1] / "external153_sources/external152.py").read_text()
            )
            assignment = next(
                (
                    n
                    for n in tree.body
                    if isinstance(n, ast.Assign)
                    and any(
                        (
                            isinstance(t, ast.Name) and t.id == "LANE_ENGINE"
                            for t in n.targets
                        )
                    )
                )
            )
            monkeypatch.setattr(
                e.protocols,
                "LANE_ENGINE",
                ast.literal_eval(assignment.value),
                raising=False,
            )
            monkeypatch.setattr(e, "DESIGN", here / "EXTERNAL_DESIGN156.json")
            rows = e.cells()
            assert len(rows) == 76
            old = e.read(
                PARENT / "../../origin155_build/audit_agent/EXTERNAL_DESIGN155.json"
            )["cells"]
            bykey = {(r["lane"], r["engine"], r["arm"], r["own_first"]): r for r in old}
            mapping = {"cpu_gate156": "cpu_fresh155", "cpu_trace156": "cpu_gate155"}
            for row in rows:
                parent = bykey[
                    row["lane"], row["engine"], mapping[row["arm"]], row["own_first"]
                ]
                for key in ("max_plies", "wall_seconds", "native_cap", "engine_budget"):
                    if key in parent or key in row:
                        assert row.get(key) == parent.get(key)
            assert len({(r["lane"], r["engine"]) for r in rows}) == 19
            assert len({r["engine"] for r in rows}) == 8

    def test_receipt_write_once_preserves_previous_failure(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            path = tmp_path / "receipt.json"
            e.write_once(path, dict(status="FAILED"))
            with self.assertRaises(RuntimeError):
                e.write_once(path, dict(status="SUCCESS"))
            assert e.read(path) == dict(status="FAILED")

    def test_missing_opponent_exit_cannot_win(self):
        for engine in sorted(e.SPAWNED_OPPONENTS):
            with self.subTest(engine=engine):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    row = scored(engine)
                    row.pop("external_exitcode")
                    e.enforce_process_exits(row)
                    assert (
                        row["native_wdl"] is None
                        and row["status"] == "EXECUTION_FAILED"
                        and (row["preclose_wdl"] == 1)
                    )

    def test_close_exception_cannot_win(self):
        for key in ["native_close_error", "external_close_error"]:
            with self.subTest(key=key):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    row = scored()
                    row[key] = "test close exception"
                    e.enforce_process_exits(row)
                    assert (
                        row["classification"] == "ambiguous_process_exit"
                        and row["native_wdl"] is None
                    )

    def test_inprocess_or_per_query_exit_scope(self):
        for engine in ["OpenSpiel", "Pons"]:
            with self.subTest(engine=engine):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    row = scored(engine)
                    row["external_exitcode"] = None
                    e.validate_outcome(row)

    def test_gnu_score_requires_board_agreement(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            row = scored("GNU Go")
            row["status"] = "TERMINAL_GNU_ADJUDICATED"
            with self.assertRaises(e.RuleError):
                e.validate_outcome(row)

    def test_failed_score_is_rejected(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            row = scored()
            row["status"] = "EXECUTION_FAILED"
            with self.assertRaises(e.RuleError):
                e.validate_outcome(row)

    def test_scored_outcome_source_parity(self):
        for mutation in [
            "not_terminal",
            "wrong_native_perspective",
            "wrong_color",
            "void",
            "bad_resignation",
        ]:
            with self.subTest(mutation=mutation):
                with self.case() as setup:
                    context, tmp_path, monkeypatch = (
                        setup.context,
                        setup.tmp_path,
                        setup.monkeypatch,
                    )
                    row = scored()
                    if mutation == "not_terminal":
                        row["final_native_state"]["terminal"] = False
                    elif mutation == "wrong_native_perspective":
                        row["final_native_state"]["outcome_first"] = -1
                    elif mutation == "wrong_color":
                        row["cell"]["own_first"] = False
                    elif mutation == "void":
                        row["final_native_state"]["metadata"]["japanese_cycle_void"] = (
                            True
                        )
                    else:
                        row.update(status="EXTERNAL_RESIGNATION", resignation_player=1)
                    with self.assertRaises(e.RuleError):
                        e.validate_outcome(row)

    def test_gnu_distinct_adjudication_is_preserved(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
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
            with self.assertRaises(e.RuleError):
                e.validate_outcome(row)

    def test_openspiel_and_resignation_sources(self):
        with self.case() as setup:
            context, tmp_path, monkeypatch = (
                setup.context,
                setup.tmp_path,
                setup.monkeypatch,
            )
            row = scored("OpenSpiel")
            row.update(
                status="TERMINAL_NATIVE_AND_OPENSPIEL",
                referee=dict(
                    terminal=True,
                    returns=[1, -1],
                    full_transcript_legal_player_agreed=True,
                ),
            )
            e.validate_outcome(row)
            row["referee"]["returns"] = [-1, 1]
            with self.assertRaises(e.RuleError):
                e.validate_outcome(row)
            row = scored()
            row.update(status="EXTERNAL_RESIGNATION", resignation_player=-1)
            row["final_native_state"]["terminal"] = False
            e.validate_outcome(row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
