#!/usr/bin/env python3
"""Origin155 external panel: CPU stopping, paid admission, frozen154 F evaluators.

The immutable152 protocol/game loop is privately bound to verified copied assets.
No original asset paths are used at runtime. Diagnostic probes are not games.
"""

from pathlib import Path
import argparse, collections, copy, datetime, functools, hashlib, importlib.util
import json, math, os, resource, subprocess, sys, time
import asset_snapshot155 as assets

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin155_causal_memory_run_20261205"
OUT = RUN / "external155"
BIN = RUN / "mcts_demo155"
OLD_D = ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204"
HELPER_PATH = OLD_D / "external152.py"
PANEL = RUN / "learning155/PANEL155.json"
PARENT_D = ROOT / "docs/research/quartz_origin154_cpu_memory_20261205"
DESIGN = D / "EXTERNAL_DESIGN155.json"
CONTRACT = D / "EXECUTION_CONTRACT155.json"
RELEASE = D / "RELEASE155.json"
MODEL_MANIFEST = D / "FROZEN_MODELS155.json"
MODEL_SEED, CAP, PHYSICAL_CAP, LOGICAL_LIMIT = 1545101, 16, 4096, 256
PROTOCOL = "--state152"
ARM_SEMANTICS = {
    "cpu_fresh155": "cpu155_fresh_exact_history",
    "cpu_gate155": "cpu155_fused_causal_header_gate_exact_demand_memory",
}
SPAWNED_OPPONENTS = {
    "Stockfish",
    "GNU Go",
    "MoHex",
    "Rapfi",
    "NN7_X1_policy",
    "Rapfi_NNUE_policy",
}
protocols = None
driver = None
_native_by_log = {}


class RuleError(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def objsha(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
    os.replace(partial, path)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"immutable155 artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def stat_identity(path):
    p = Path(path)
    s = p.stat()
    return (
        str(p.resolve()),
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mtime_ns,
        s.st_ctime_ns,
    )


@functools.lru_cache(maxsize=64)
def fingerprint_at(identity):
    path = Path(identity[0])
    raw = path.read_bytes()
    if stat_identity(path) != identity:
        raise RuleError("model changed while computing identity")
    if len(raw) < 20 or raw[:8] != b"QZ139MLP":
        raise RuleError("native model header mismatch")
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
        fnv1a64=protocols.fnv_bytes(raw),
        n_actions=int.from_bytes(raw[16:20], "little"),
    )


def fingerprint(path):
    return fingerprint_at(stat_identity(path))


def integer(value, field):
    x = value.get(field)
    if type(x) is not int or x < 0:
        raise RuleError(f"missing/noninteger/negative155 count: {field}")
    return x


def model_path(lane):
    return driver.frozen_model(lane)


def initialize():
    global protocols, driver
    if protocols is not None:
        return
    import research155

    driver = research155
    if driver.ROOT != ROOT or driver.RUN != RUN:
        raise RuleError("driver155 root/RUN binding mismatch")
    protocols, manifest, paths = assets.configured_protocols(ROOT, RUN, OUT)
    protocols.RuleError = RuleError
    assets.load_runtime_pyspiel(paths)
    configure_protocols()


def validate_search(sr, state, arm, model):
    if arm not in ARM_SEMANTICS:
        raise RuleError("unsupported155 external arm")
    for key, expected in dict(
        arm=arm,
        arm_semantics=ARM_SEMANTICS[arm],
        requested_iters=PHYSICAL_CAP,
        physical_cap=PHYSICAL_CAP,
        logical_limit=LOGICAL_LIMIT,
        cpu_budget_ns=driver.cpu_budget(state["lane"], CAP),
    ).items():
        if sr.get(key) != expected:
            raise RuleError("native155 contract mismatch: " + key)
    n = integer(sr, "iterations")
    p = integer(sr, "physical_budget_used")
    if p != integer(sr, "evaluator_calls") or p != integer(
        sr, "root_evaluator_calls"
    ) + integer(sr, "iteration_evaluator_calls"):
        raise RuleError("native155 root-inclusive accounting mismatch")
    if p > PHYSICAL_CAP or n > LOGICAL_LIMIT or sr["root_evaluator_calls"] > 1:
        raise RuleError("native155 safety cap exceeded")
    if integer(sr, "root_visits") != n or integer(sr, "work_tokens_used") != n:
        raise RuleError("native155 fresh work count mismatch")
    for key in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        if sr.get("memory", {}).get(key) != 0:
            raise RuleError("native155 memory epoch/fresh invariant: " + key)
    if (
        sr.get("revalidation_forwards") != 0
        or sr.get("n_actions") != state["n_actions"]
    ):
        raise RuleError("native155 action/forward contract mismatch")
    if state["terminal"]:
        if (
            p
            or n
            or sr.get("stop_reason") != "native_terminal"
            or sr.get("chosen") is not None
            or sr.get("policy") != []
        ):
            raise RuleError("terminal155 work/action contract mismatch")
        validate_controller(sr, state, arm)
        return
    used = integer(sr, "cpu_used_at_stop_ns")
    budget = sr["cpu_budget_ns"]
    cpu = used >= budget
    physical = p == PHYSICAL_CAP
    logical = n == LOGICAL_LIMIT
    if not (cpu or physical or logical):
        raise RuleError("native155 stopped without a met condition")
    expected = (
        ("cpu_budget_root_minimum" if n == 0 else "cpu_budget_exhausted")
        if cpu
        else ("physical_safety_cap" if physical else "logical_safety_cap")
    )
    if (
        sr.get("stop_reason") != expected
        or sr.get("cpu_clock") != "CLOCK_PROCESS_CPUTIME_ID"
    ):
        raise RuleError("native155 stop precedence/clock mismatch")
    for key, value in (
        ("cpu_condition_met", cpu),
        ("physical_condition_met", physical),
        ("logical_condition_met", logical),
    ):
        if sr.get(key) is not value:
            raise RuleError("native155 stop flag mismatch: " + key)
    over = integer(sr, "cpu_threshold_overrun_ns")
    final = integer(sr, "final_completed_quantum_cpu_ns")
    if over != max(0, used - budget) or (cpu and n and over > final):
        raise RuleError("native155 CPU quantum overrun mismatch")
    if integer(sr, "max_completed_quantum_cpu_ns") < final:
        raise RuleError("native155 quantum maximum mismatch")
    for key in ("post_stop_cpu_ns", "initialization_cpu_ns"):
        integer(sr, key)
    if sr.get("cpu_exhausted_before_simulation") is not (cpu and n == 0):
        raise RuleError("native155 root minimum flag mismatch")
    fp = fingerprint(model)
    for key, value in dict(
        model_path=str(model),
        model_digest=fp["fnv1a64"],
        model_bytes=fp["bytes"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
    ).items():
        if sr.get(key) != value:
            raise RuleError("native155 loaded model identity mismatch: " + key)
    if fp["n_actions"] != state["n_actions"]:
        raise RuleError("native155 model action dimension mismatch")
    chosen = sr.get("chosen")
    if not isinstance(chosen, dict) or chosen != protocols.typed(
        state, move_id=chosen.get("move_id")
    ):
        raise RuleError("native155 chosen descriptor differs from typed legal action")
    policy = sr.get("policy")
    if not isinstance(policy, list) or not policy:
        raise RuleError("native155 missing normalized policy")
    for row in policy:
        if (
            type(row.get("visits")) is not int
            or row["visits"] < 0
            or not isinstance(row.get("prob"), (int, float))
            or not math.isfinite(row["prob"])
            or row["prob"] < 0
        ):
            raise RuleError("native155 invalid policy count/mass")
    if (
        sum(x["visits"] for x in policy) != n
        or abs(sum(x["prob"] for x in policy) - 1) > 2e-5
    ):
        raise RuleError("native155 policy mass/fresh visits do not conserve")
    validate_controller(sr, state, arm)
    if sr["memory"].get("memory_admit") is not sr.get("memory_admit"):
        raise RuleError("gate155 memory receipt mismatch")


def validate_controller(sr, state, arm):
    controller = sr.get("controller155")
    if not isinstance(controller, dict):
        raise RuleError("missing155 causal controller receipt")
    index = integer(controller, "controller_query_index")
    if integer(controller, "controller_next_query_index") != index + 1:
        raise RuleError("155 ordinal advancement mismatch")
    paid = arm == "cpu_gate155" and not state["terminal"]
    if controller.get("controller_applicable") is not paid:
        raise RuleError("155 controller applicability mismatch")
    timers = ("header_cpu_ns", "gate_artifact_load_cpu_ns", "gate_inference_cpu_ns")
    for field in timers:
        integer(controller, field)
    if not paid:
        if any(controller[field] != 0 for field in timers):
            raise RuleError("bare/terminal155 unexpectedly paid a native gate")
        expected = None if state["terminal"] else False
        if controller.get("memory_admit") is not expected:
            raise RuleError("bare/terminal155 admission mismatch")
        for field in (
            "raw_header",
            "feature_vector_before_blinding",
            "feature_vector_used",
            "learned_score_ms",
            "learned_memory_admit",
            "gate_artifact_digest",
        ):
            if controller.get(field) is not None:
                raise RuleError(
                    "bare/terminal155 has unexpected gate metadata: " + field
                )
        if not state["terminal"] and (
            sr.get("gate_decision") is not None or sr.get("memory_admit") is not False
        ):
            raise RuleError("fresh155 must disable resident memory")
        return
    gate = sr.get("gate_decision")
    if gate != controller or type(controller.get("memory_admit")) is not bool:
        raise RuleError("paid155 controller/driver receipt mismatch")
    artifact = RUN / "gate155/GATE155.json"
    raw = artifact.read_bytes()
    if gate.get("gate_sha256") != hashlib.sha256(raw).hexdigest():
        raise RuleError("gate155 SHA identity changed")
    if (
        gate.get("gate_artifact_digest") != protocols.fnv_bytes(raw)
        or gate.get("gate_artifact_digest_kind")
        != "fnv1a64_noncryptographic_bytes_index"
        or gate.get("gate_artifact_bytes") != len(raw)
    ):
        raise RuleError("gate155 native byte identity mismatch")
    score = gate.get("learned_score_ms")
    if type(score) not in (int, float) or not math.isfinite(score):
        raise RuleError("invalid155 millisecond gate score")
    learned, due = score > 0, index % 16 == 0
    if (
        gate.get("learned_memory_admit") is not learned
        or gate.get("revival_due") is not due
    ):
        raise RuleError("155 learned/ordinal routing mismatch")
    if gate.get("revival_selected") is not (due and not learned):
        raise RuleError("155 actual revival override mismatch")
    if (
        gate.get("memory_admit") is not (learned or due)
        or sr.get("memory_admit") is not gate["memory_admit"]
    ):
        raise RuleError("155 actual native routing mismatch")
    if gate.get("routing_override") != "none":
        raise RuleError("external G unexpectedly overrides learned/revival routing")
    if gate.get("feature_schema") != "quartz_memory_header155_v1":
        raise RuleError("155 causal feature schema mismatch")
    before, used = (
        gate.get("feature_vector_before_blinding"),
        gate.get("feature_vector_used"),
    )
    for vector in (before, used):
        if (
            not isinstance(vector, list)
            or len(vector) != 12
            or any(
                type(v) not in (int, float)
                or not math.isfinite(v)
                or not -16 <= v <= 16
                for v in vector
            )
        ):
            raise RuleError("invalid155 feature vector")
    if before != used:
        raise RuleError("external G unexpectedly blinded its resident features")
    header = gate.get("raw_header")
    if (
        not isinstance(header, dict)
        or header.get("n_actions") != state["n_actions"]
        or header.get("logical_limit") != LOGICAL_LIMIT
        or header.get("physical_cap") != PHYSICAL_CAP
        or header.get("cpu_budget_ns") != sr["cpu_budget_ns"]
    ):
        raise RuleError("155 prequery header resource identity mismatch")


class NativeProcessView:
    def __init__(self, owner):
        self.owner = owner

    @property
    def p(self):
        return self.owner.inner.p

    @property
    def log(self):
        return self.owner.inner.log

    @property
    def maxrss_kib(self):
        return (self.owner.life or {}).get(
            "peak_rss_kib", self.owner.inner.peak_rss_kib
        )


class Native:
    """Only interface adaptation; resource enforcement remains in research155."""

    def __init__(self, log):
        self.inner = driver.Native(log)
        self.p = NativeProcessView(self)
        self._operations = []
        self.life = None
        self.next_controller_index = 0
        _native_by_log[str(Path(log))] = self

    @property
    def state(self):
        return self.inner.state

    @property
    def pending(self):
        return self.inner.pending

    def _sync(self):
        for item in self.inner.operations[len(self._operations) :]:
            receipt = item["response"]
            receipt["client_request_wall_ns"] = item["client_wall_ns"]
            receipt["client_process_cpu_ns"] = item["client_cpu_ns"]
            self._operations.append(
                dict(
                    cmd=item["request"]["cmd"], request=item["request"], receipt=receipt
                )
            )

    @property
    def operations(self):
        self._sync()
        return self._operations

    def open(self, lane, history, deadline, features=False):
        state = self.inner.open(lane, history, features=features, deadline=deadline)
        self.next_controller_index = 0
        return state

    def step(self, move_id, deadline):
        return self.inner.step(move_id, deadline=deadline)

    def req(self, request, deadline):
        return self.inner.request(request, deadline)

    def search(self, arm, model, seed, deadline):
        result = self.inner.search(
            arm,
            model,
            iters=CAP,
            seed=seed,
            deadline=deadline,
            resource="cpu",
            include_scores=False,
        )
        validate_search(result, self.state, arm, model)
        if (
            result["controller155"]["controller_query_index"]
            != self.next_controller_index
        ):
            raise RuleError("external155 session ordinal sequence mismatch")
        self.next_controller_index += 1
        self._sync()
        return result

    def close(self):
        try:
            self.life = self.inner.close()
            return self.life
        finally:
            self._sync()


def cells():
    rows = read(DESIGN)["cells"]
    if len(rows) != 76 or any(row["arm"] not in ARM_SEMANTICS for row in rows):
        raise RuleError("frozen155 route count/arms differ")
    expected = {(lane, engine) for lane, engine in protocols.LANE_ENGINE.items()} | {
        ("gomoku7", "NN7_X1_policy"),
        ("rapfi15", "Rapfi_NNUE_policy"),
    }
    if {(row["lane"], row["engine"]) for row in rows} != expected:
        raise RuleError("155 actual engine inventory differs from frozen design")
    return copy.deepcopy(rows)


def fresh_openings():
    openings, evidence = {}, {}
    for lane in sorted({row["lane"] for row in cells()}):
        root = driver.roots(lane, "play")[0]
        if root.get("initial_options", {}) != {}:
            raise RuleError("unsupported nondefault155 external opening origin")
        if root["state"]["terminal"] or root["state"]["history"] != root["history"]:
            raise RuleError("invalid155 frozen opening root")
        openings[lane] = root["history"]
        evidence[lane] = copy.deepcopy(root)
    return openings, evidence


def static_spec():
    return dict(
        schema="origin155_external_spec/v1",
        cells=cells(),
        core_games=68,
        specialist_games=8,
        native_arms=ARM_SEMANTICS,
        protocol=PROTOCOL,
        nominal_cap=CAP,
        physical_safety_cap=PHYSICAL_CAP,
        logical_safety_cap=LOGICAL_LIMIT,
        max_workers=1,
        model_seed=MODEL_SEED,
        model_arm="historical154_F",
        cpu_budget_rule="max(1000,round(calibration155 lane median fresh32 stop CPU*16/32))",
        model_scope="Same immutable completed154 F evaluator for both155 CPU arms; no external-specific fitting",
        opening_source=str(PANEL),
        learning_panel_source=str(PANEL),
        source_panel_relation="Fresh155 play[0]; exclude retained152/153/154 root keys; no all-trajectory disjointness claim",
        budgets=dict(
            Stockfish_nodes=512,
            GNU_level=1,
            GNU_seed=1527901,
            Rapfi_ms=100,
            Rapfi_threads=1,
            MoHex_max_games=128,
            MoHex_max_time_s=1,
            MoHex_threads=1,
            MoHex_perform_pre_search=False,
            MoHex_use_root_data=False,
            Pons_query_s=6,
            core_game_wall_s=180,
            specialist_game_wall_s=240,
        ),
        blockers=protocols.BLOCKED,
        asset_scope="15 named inputs; model/ISA aliases are not independent engines",
        interpretation="Finite heterogeneous external diagnostic with fresh roots and paid fused controller; no equal-compute or general-strength claim.",
    )


def verify_locks(locks):
    for path, expected in locks.items():
        if not Path(path).is_file() or sha(path) != expected:
            raise RuleError("frozen155 input changed: " + path)


def source_binding(plan):
    return dict(
        source_path=str(Path(__file__).resolve()),
        source_sha256=plan["locks"][str(Path(__file__).resolve())],
        helper_path=str(HELPER_PATH),
        helper_sha256=plan["locks"][str(HELPER_PATH)],
        driver_sha256=plan["locks"][str(D / "research155.py")],
        source_commit=plan["source_commit"],
        native_protocol=PROTOCOL,
        root_plan_sha256=plan["root_plan_sha256"],
        asset_manifest_sha256=plan["asset_manifest_sha256"],
    )


def verify_plan(plan):
    if plan["cells"] != cells() or plan["native_arms"] != ARM_SEMANTICS:
        raise RuleError("frozen155 external design differs")
    verify_locks(plan["locks"])
    openings, evidence = fresh_openings()
    if plan["openings"] != openings or plan["opening_evidence"] != evidence:
        raise RuleError("frozen155 fresh openings changed")
    return source_binding(plan)


def prepare():
    initialize()
    OUT.mkdir(parents=True, exist_ok=True)
    driver.guard(require_release=False)
    write_once(OUT / "SPEC.json", static_spec())
    target = OUT / "PLAN.json"
    if target.exists():
        plan = read(target)
        verify_plan(plan)
        return plan
    openings, evidence = fresh_openings()
    manifest, paths = assets.runtime_paths(RUN, root=ROOT)
    adoption = read(D / "ASSET_MATERIALIZATION155.json")
    if adoption.get("status") != "IMPLEMENTATION_VERIFIED" or adoption[
        "inherited_manifest_sha256"
    ] != sha(RUN / assets.MANIFEST_REL):
        raise RuleError("155 copied asset adoption verification missing")
    repair = read(PARENT_D / "MOHEX_REPAIR154.json")
    if repair.get("status") != "IMPLEMENTATION_VERIFIED" or repair.get(
        "parameters"
    ) != {"perform_pre_search": False, "use_root_data": False}:
        raise RuleError("inherited MoHex repair receipt missing")
    alias_entry = manifest["frozen_inputs"]["external_plan153"]
    alias_path = RUN / alias_entry["relative_to_run"]
    if (
        sha(alias_path)
        != manifest["source_to_snapshot"][alias_entry["source_path"]]["sha256"]
    ):
        raise RuleError("inherited alias provenance changed")
    aliases = read(alias_path)["rapfi_alias_coverage"]
    lockfiles = [
        alias_path,
        BIN,
        Path(__file__).resolve(),
        HELPER_PATH,
        D / "asset_snapshot155.py",
        PARENT_D / "asset_snapshot154.py",
        D / "research155.py",
        D / "gate155.py",
        D / "common155.py",
        OLD_D / "learning152.py",
        OLD_D / "INVENTORY152.json",
        CONTRACT,
        D / "NUMERICS155.md",
        D / "PLAN155.json",
        MODEL_MANIFEST,
        PARENT_D / "MOHEX_REPAIR154.json",
        PARENT_D / "ASSET_BACKUP154.json",
        D / "ASSET_MATERIALIZATION155.json",
        DESIGN,
        RUN / assets.MANIFEST_REL,
        RUN / "gate155/GATE155.json",
        driver.BUDGET,
        PANEL,
        OUT / "SPEC.json",
    ]
    lockfiles += [
        ROOT / q
        for q in (
            "src/mcts/state152.rs",
            "src/mcts/memory152.rs",
            "src/mcts/memory153.rs",
            "src/mcts/memory154.rs",
            "src/mcts/memory155.rs",
            "src/mcts/hetero139_nn.rs",
            "src/games/go.rs",
            "src/games/chess.rs",
            "quartz/models_torch.py",
            "quartz/training_catalog.py",
            "quartz/game_adapters.py",
        )
    ]
    lockfiles += list(paths.values())
    locks = {str(p): sha(p) for p in lockfiles}
    plan = dict(
        schema="origin155_external_plan/v1",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cells=cells(),
        planned_games=76,
        native_arms=ARM_SEMANTICS,
        openings=openings,
        opening_evidence=evidence,
        learning_panel_sha256=sha(PANEL),
        opening_replay_required=True,
        opening_source="fresh155 play[0]",
        root_plan_sha256=sha(D / "PLAN155.json"),
        asset_manifest_sha256=sha(RUN / assets.MANIFEST_REL),
        locks=locks,
        blocked=protocols.BLOCKED,
        rapfi_alias_coverage=aliases,
        rapfi_alias_inventory_scope="inherited immutable metadata; current selected runtime verified independently; no live source path lookup",
        model_bindings="BINDINGS.json; actual154 F provenance and155 copied immutable bytes",
        native_cpu_budgets_ns={lane: driver.cpu_budget(lane, CAP) for lane in openings},
        mohex_repair_sha256=sha(PARENT_D / "MOHEX_REPAIR154.json"),
        runtime_paths={k: str(p) for k, p in paths.items()},
        required_named_inputs=manifest["required_named_inputs"],
    )
    verify_plan(plan)
    write_once(target, plan)
    return plan


def check_fit(lane):
    manifest = read(MODEL_MANIFEST)
    entry = manifest["lanes"][lane]
    model = model_path(lane)
    fp = fingerprint(model)
    if (
        str(model) != entry["F"]["path"]
        or fp["sha256"] != entry["F"]["sha256"]
        or fp["bytes"] != entry["F"]["bytes"]
    ):
        raise RuleError("copied154 F model differs from155 manifest")
    proof = entry["provenance"]
    receipt = RUN / "frozen_provenance154" / lane / "F.fit.json"
    if (
        str(receipt) != proof["F.fit.json"]["path"]
        or sha(receipt) != proof["F.fit.json"]["sha256"]
    ):
        raise RuleError("copied154 fit receipt differs from155 manifest")
    fit = read(receipt)
    for key, value in (
        ("status", "completed"),
        ("updates", 48),
        ("lane", lane),
        ("seed", MODEL_SEED),
        ("arm", "F"),
    ):
        if fit.get(key) != value:
            raise RuleError("historical154 fit identity mismatch: " + key)
    if (
        fit.get("final_sha256") != fp["sha256"]
        or fit.get("initial_sha256") == fp["sha256"]
        or fit.get("model_alias_init") is True
    ):
        raise RuleError("historical154 changed-weight/final identity mismatch")
    if "model_path" in fit and fit["model_path"] != entry["F"]["source"]:
        raise RuleError("historical154 original model path mismatch")
    inputs = {
        "plan_sha256": (RUN / "frozen_provenance154/PLAN154.json", manifest["plan"]),
        "teacher_sha256": (
            RUN / "frozen_provenance154" / lane / "teachers.json",
            proof["teachers.json"],
        ),
        "initial_sha256": (
            RUN / "frozen_provenance154" / lane / "init.bin",
            proof["init.bin"],
        ),
    }
    provenance = {}
    for key, (path, declared) in inputs.items():
        digest = sha(path)
        if (
            str(path) != declared["path"]
            or digest != declared["sha256"]
            or fit.get(key) != digest
        ):
            raise RuleError("historical154 fit provenance mismatch: " + key)
        provenance[key] = dict(path=str(path), sha256=digest)
    return dict(
        path=str(model),
        **fp,
        fit_receipt=str(receipt),
        fit_receipt_sha256=sha(receipt),
        initial_sha256=fit["initial_sha256"],
        updates=48,
        historical_fit_only=True,
        provenance=provenance,
    )


def bind_models(plan):
    verify_plan(plan)
    models = {lane: check_fit(lane) for lane in plan["openings"]}
    for lane, model in models.items():
        if model["n_actions"] != plan["opening_evidence"][lane]["state"]["n_actions"]:
            raise RuleError("frozen154 model action dimension mismatch")
    binding = dict(
        schema="origin155_external_bindings/v1",
        plan_sha256=sha(OUT / "PLAN.json"),
        source_binding=source_binding(plan),
        models=models,
        blocked={},
        selection="same frozen actual154 F seed1545101 evaluator for fresh/gate CPU arms; no155 learning credit",
    )
    write_once(OUT / "BINDINGS.json", binding)
    return binding


def verify_bindings(plan, binding):
    verify_plan(plan)
    if binding.get("plan_sha256") != sha(OUT / "PLAN.json") or binding.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("155 binding source/plan mismatch")
    if set(binding["models"]) != set(plan["openings"]) or binding.get("blocked"):
        raise RuleError("all frozen155 routes must be bound")
    for lane, model in binding["models"].items():
        if check_fit(lane) != model:
            raise RuleError("bound155 model/provenance changed: " + lane)


def require_release():
    initialize()
    driver.guard(require_release=True)
    return read(RELEASE)


def replay_openings(plan):
    path = OUT / "OPENING_REPLAY155.json"
    if path.exists():
        old = read(path)
        if (
            old["plan_sha256"] != sha(OUT / "PLAN.json")
            or old.get("status") != "VERIFIED"
        ):
            raise RuleError("155 opening replay receipt mismatch")
        return old
    if list(OUT.glob("replay_*.native.jsonl*")):
        raise RuleError("unreceipted155 opening replay retained; no silent overwrite")
    rows = []
    compare = (
        "config",
        "history",
        "history_debug",
        "history_digest",
        "current_player",
        "legal",
        "terminal",
        "n_actions",
        "encoder_revision",
        "metadata",
        "raw_planes",
        "x256",
    )
    for lane, history in plan["openings"].items():
        n = None
        try:
            n = Native(OUT / f"replay_{lane}.native.jsonl")
            deadline = time.monotonic() + 60
            n.open(lane, [], deadline)
            for action in history:
                protocols.typed(n.state, move_id=action)
                n.step(action, deadline)
            state = n.req(
                dict(
                    cmd="inspect",
                    session_id=n.state["session_id"],
                    include_features=True,
                ),
                deadline,
            )
            expected = plan["opening_evidence"][lane]["state"]
            for key in compare:
                if state.get(key) != expected.get(key):
                    raise RuleError(f"155 frozen opening replay mismatch: {lane}/{key}")
            if any(x["cmd"] == "search" for x in n.operations):
                raise RuleError("opening replay performed native search")
        except BaseException as error:
            write_once(
                path,
                dict(
                    schema="origin155_external_opening_replay/v1",
                    status="FAILED",
                    plan_sha256=sha(OUT / "PLAN.json"),
                    rows=rows,
                    failed_lane=lane,
                    error=repr(error),
                    new_games=0,
                    new_native_searches=0,
                ),
            )
            raise
        finally:
            if n is not None:
                n.close()
        if n.p.p.returncode != 0:
            raise RuleError("155 opening replay native process failed")
        rows.append(
            dict(
                lane=lane,
                history=history,
                current_state_identity=objsha({k: state.get(k) for k in compare}),
                old_state_identity=objsha({k: expected.get(k) for k in compare}),
                log=str(n.p.log),
                log_sha256=sha(n.p.log),
                native_exitcode=0,
            )
        )
    result = dict(
        schema="origin155_external_opening_replay/v1",
        status="VERIFIED",
        plan_sha256=sha(OUT / "PLAN.json"),
        lanes=len(rows),
        rows=rows,
        new_games=0,
        new_native_searches=0,
        scope="Exact replay of preselected fresh155 play[0] history/config/legal/features; no search or outcome selection",
    )
    write_once(path, result)
    return result


def adapted(value):
    value = copy.deepcopy(value)
    if (
        isinstance(value, dict)
        and isinstance(value.get("schema"), str)
        and "152" in value["schema"]
    ):
        value["inherited_protocol_schema"] = value["schema"]
        value["schema"] = value["schema"].replace("152", "155")
        value["adapter_source_sha256"] = sha(__file__)
        value["protocol_source_sha256"] = sha(HELPER_PATH)
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        value["native_contract"] = (
            "lane-calibrated CPU threshold; root-inclusive physical<=4096; logical<=256; quantum overshoot explicit"
        )
        value["same_opening_population_as152"] = False
        value["opening_population"] = "fresh155 play[0]"
        value["native_process_cost_scope"] = (
            "wait4 lifetime of this native child, including fused header/gate; nested diagnostics are not added again"
        )
        value["whole_game_cost_scope"] = (
            "runner process CPU plus RUSAGE_CHILDREN delta, including native and opponents; nested counters are non-additive"
        )
    return value


def adapter_save(path, value):
    save(path, adapted(value))


def adapter_write_once(path, value):
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        instance = _native_by_log.get(
            str(OUT / (value["cell"]["id"] + ".native.jsonl"))
        )
        if instance is not None:
            value["native_process_started"] = True
            value["native_pid"] = instance.inner.p.pid
            value["native_process_lifetime"] = instance.life
        else:
            value["native_process_started"] = False
        enforce_process_exits(value)
        validate_outcome(value)
        gates = [
            x["receipt"]["search"].get("gate_decision")
            for x in value.get("native_operations", [])
            if x["cmd"] == "search" and isinstance(x["receipt"].get("search"), dict)
        ]
        value["answered_gate_inferences"] = sum(g is not None for g in gates)
        value["answered_native_header_cpu_ns"] = sum(
            g["header_cpu_ns"] for g in gates if g is not None
        )
        value["answered_native_gate_load_cpu_ns"] = sum(
            g["gate_artifact_load_cpu_ns"] for g in gates if g is not None
        )
        value["answered_native_gate_inference_cpu_ns"] = sum(
            g["gate_inference_cpu_ns"] for g in gates if g is not None
        )
        value["answered_revival_overrides"] = sum(
            g["revival_selected"] for g in gates if g is not None
        )
        value["gate_cost_scope"] = (
            "Nested native process diagnostics; never add to wait4 or game lifetime CPU. Unanswered native queries may lack a returned receipt."
        )
    write_once(path, adapted(value))


def configure_protocols():
    protocols.ROOT, protocols.RUN, protocols.OUT, protocols.BIN = ROOT, RUN, OUT, BIN
    protocols.D = OUT / "protocol_receipts"
    protocols.Native = Native
    protocols.ARM_SEMANTICS = ARM_SEMANTICS
    protocols.MODEL_SEED = MODEL_SEED
    protocols.model_path = model_path
    protocols.validate_search = validate_search
    protocols.verify_plan_locks = verify_plan
    protocols.verify_bindings = verify_bindings
    protocols.active_source_binding = source_binding
    protocols.static_spec = static_spec
    protocols.save, protocols.write_once = adapter_save, adapter_write_once


def validate_resume(record, cell, plan, binding):
    if record.get("cell") != cell or record.get("plan_sha256") != sha(
        OUT / "PLAN.json"
    ):
        raise RuleError("existing155 receipt has a different cell/plan")
    if record.get("binding_sha256") != sha(OUT / "BINDINGS.json") or record.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("existing155 receipt has a different binding/source")
    if record.get("binary_sha256") != plan["locks"][str(BIN)]:
        raise RuleError("existing155 receipt has a different native binary")
    if record.get("model_sha256") != binding["models"][cell["lane"]]["sha256"]:
        raise RuleError("existing155 receipt has a different actual model")
    validate_outcome(record)


def validate_outcome(record):
    scored = {
        "TERMINAL_NATIVE",
        "TERMINAL_NATIVE_AND_OPENSPIEL",
        "TERMINAL_GNU_ADJUDICATED",
        "EXTERNAL_RESIGNATION",
    }
    unscored = {
        "BLOCKED_MODEL",
        "BLOCKED_ROUTE",
        "CENSORED_PLY",
        "CENSORED_WALL",
        "NATIVE_JAPANESE_CYCLE_VOID",
        "RULE_INCOMPATIBLE",
        "EXECUTION_FAILED",
    }
    status, value = record.get("status"), record.get("native_wdl")
    if status not in scored | unscored:
        raise RuleError("incomplete/unknown155 receipt retained; do not silently retry")
    if status in unscored and value is not None:
        raise RuleError("155 failed/censored/blocked/void game cannot be scored")
    if status in scored:
        if type(value) not in (int, float) or value not in (-1, 0, 1):
            raise RuleError("155 scored game requires a valid WDL")
        if process_exit_issues(record):
            raise RuleError("155 scored game requires clean process exits")
        first = record.get("cell", {}).get("own_first")
        sign = record.get("native_player_sign")
        if (
            type(first) is not bool
            or type(sign) is not int
            or sign != (1 if first else -1)
        ):
            raise RuleError("155 native player sign differs from frozen color")
        state = record.get("final_native_state", {})
        if status == "EXTERNAL_RESIGNATION":
            if (
                value != 1
                or record.get("resignation_player") != -sign
                or state.get("current_player") != -sign
                or state.get("terminal") is not False
            ):
                raise RuleError("155 resignation outcome/player/state mismatch")
        else:
            outcome = state.get("outcome_first")
            if (
                state.get("terminal") is not True
                or type(outcome) not in (int, float)
                or outcome not in (-1, 0, 1)
            ):
                raise RuleError(
                    "155 scored terminal receipt lacks a valid terminal native outcome"
                )
            if state.get("metadata", {}).get("japanese_cycle_void"):
                raise RuleError("155 Japanese cycle void cannot be scored")
            if status == "TERMINAL_GNU_ADJUDICATED":
                adjudication = record.get("adjudication", {})
                declared = adjudication.get("outcome_first")
                if (
                    type(declared) not in (int, float)
                    or declared not in (-1, 0, 1)
                    or value != declared * sign
                ):
                    raise RuleError("155 GNU outcome perspective mismatch")
                if record.get("native_raw_wdl") != outcome * sign or record.get(
                    "score_disagreement"
                ) is not (declared != outcome):
                    raise RuleError(
                        "155 GNU/native score disagreement provenance mismatch"
                    )
            elif value != outcome * sign:
                raise RuleError("155 native terminal outcome perspective mismatch")
            if status == "TERMINAL_NATIVE_AND_OPENSPIEL":
                referee = record.get("referee", {})
                if (
                    referee.get("terminal") is not True
                    or referee.get("returns") != [outcome, -outcome]
                    or referee.get("full_transcript_legal_player_agreed") is not True
                ):
                    raise RuleError("155 OpenSpiel terminal outcome parity mismatch")
    if (
        status == "TERMINAL_GNU_ADJUDICATED"
        and record.get("adjudication", {}).get("board_agreement") is not True
    ):
        raise RuleError("155 GNU score requires exact terminal board agreement")


def process_exit_issues(record):
    issues = []
    if record.get("native_exitcode") != 0:
        issues.append("native process exit is not confirmed zero")
    if "native_close_error" in record:
        issues.append("native close raised an exception")
    engine = record.get("cell", {}).get("engine")
    if engine in SPAWNED_OPPONENTS:
        if record.get("external_exitcode") != 0:
            issues.append("spawned opponent exit is not confirmed zero")
    elif engine not in ("Pons", "OpenSpiel"):
        issues.append("unknown opponent process contract")
    elif record.get("external_exitcode") not in (None, 0):
        issues.append("opponent exit is nonzero")
    if "external_close_error" in record:
        issues.append("opponent close raised an exception")
    return issues


def enforce_process_exits(record):
    if record.get("native_wdl") is None:
        return record
    issues = process_exit_issues(record)
    if issues:
        record.setdefault("preclose_status", record.get("status"))
        record.setdefault("preclose_wdl", record["native_wdl"])
        record.update(
            status="EXECUTION_FAILED",
            native_wdl=None,
            classification="ambiguous_process_exit",
            process_exit_issues=issues,
            error="score removed because clean process termination is not established",
        )
        protocols.finalize_counts(record)
    return record


def summarize(plan):
    initialize()
    binding = read(OUT / "BINDINGS.json")
    verify_bindings(plan, binding)
    records = []
    for cell in plan["cells"]:
        path = OUT / (cell["id"] + ".json")
        if path.exists():
            row = read(path)
            validate_resume(row, cell, plan, binding)
            records.append(row)
    report = adapted(protocols.summarize(plan))
    started = sum(r.get("native_process_started") is True for r in records)
    report.update(
        actual_game_processes_started=started,
        planned_receipts=len(plan["cells"]),
        actual_game_coverage_complete=started == len(plan["cells"]),
        priority_score=0,
        source_panel_is_reused=False,
        source_panel_sha256=sha(PANEL),
        native_budget_contract=static_spec()["native_arms"],
        known_native_evaluator_calls=sum(
            r.get("answered_physical_evaluator_calls", 0) for r in records
        ),
        games_with_unknown_native_evaluator_calls=sum(
            bool(r.get("physical_evaluator_calls_unknown")) for r in records
        ),
        answered_gate_inferences=sum(
            r.get("answered_gate_inferences", 0) for r in records
        ),
        native_process_cpu_ns=sum(
            (r.get("native_process_lifetime") or {}).get("cpu_ns", 0) for r in records
        ),
        executed_scope="Immutable cell receipts including failures/censors; actual starts and scores separate",
    )
    save(OUT / "SUMMARY.json", report)
    save(D / "EXTERNAL_RESULTS155.json", report)
    return report


def audit(plan):
    initialize()
    binding = read(OUT / "BINDINGS.json")
    verify_bindings(plan, binding)
    errors = []
    searches = 0
    receipts = []
    for cell in plan["cells"]:
        path = OUT / (cell["id"] + ".json")
        if not path.exists():
            errors.append(dict(id=cell["id"], error="missing receipt"))
            continue
        row = read(path)
        try:
            validate_resume(row, cell, plan, binding)
            expected_counts = protocols.count_answered_evaluations(
                row.get("native_operations", []), row.get("unreceipted_native_request")
            )
            for key, value in expected_counts.items():
                if row.get(key) != value:
                    raise RuleError("physical counter mismatch: " + key)
            state = None
            next_ordinal = 0
            for operation in row.get("native_operations", []):
                response = operation["receipt"]
                command = operation["cmd"]
                if not response.get("ok"):
                    continue
                if command in ("open", "step", "inspect"):
                    state = response
                    if command == "open":
                        next_ordinal = 0
                elif command == "search":
                    if state is None:
                        raise RuleError("search lacks preceding native state")
                    validate_search(
                        response["search"], state, cell["arm"], model_path(cell["lane"])
                    )
                    searches += 1
                    if (
                        response["search"]["controller155"]["controller_query_index"]
                        != next_ordinal
                    ):
                        raise RuleError("audited155 ordinal sequence mismatch")
                    next_ordinal += 1
            if row.get("native_process_started") and not row.get(
                "native_process_lifetime"
            ):
                raise RuleError("native lifetime missing")
        except Exception as error:
            errors.append(dict(id=cell["id"], error=repr(error)))
        receipts.append(dict(id=cell["id"], path=str(path), sha256=sha(path)))
    report = dict(
        schema="origin155_external_audit/v1",
        status="PASS_SCOPED"
        if not errors and len(receipts) == 76
        else "FAILED_OR_INCOMPLETE",
        plan_sha256=sha(OUT / "PLAN.json"),
        checked_games=len(receipts),
        checked_searches=searches,
        new_games=0,
        new_searches=0,
        errors=errors,
        receipts=receipts,
    )
    save(OUT / "AUDIT155.json", report)
    return report


def run(selected=None):
    release = require_release()
    plan = prepare()
    binding = bind_models(plan)
    begin = time.monotonic()
    parent = time.process_time_ns()
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    verify_bindings(plan, binding)
    replay = replay_openings(plan)
    if not (OUT / "SPECIALIST_PROBES.json").exists() and list(
        OUT.glob("probe_*.jsonl*")
    ):
        raise RuleError("unreceipted155 specialist probe retained")
    probes = protocols.probe_specialists()
    if probes["plan_sha256"] != sha(OUT / "PLAN.json"):
        raise RuleError("specialist probe plan mismatch")
    for engine, result in probes["results"].items():
        if result.get("status") == "READY" and (
            result.get("native_exitcode") != 0 or result.get("exitcode") != 0
        ):
            raise RuleError("specialist probe clean exits missing: " + engine)
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    setup = dict(
        schema="origin155_external_setup/v1",
        release=release,
        release_sha256=sha(RELEASE),
        plan_sha256=sha(OUT / "PLAN.json"),
        binding_sha256=sha(OUT / "BINDINGS.json"),
        replay_sha256=sha(OUT / "OPENING_REPLAY155.json"),
        setup_parent_cpu_ns=time.process_time_ns() - parent,
        setup_children_cpu_ns=round(
            1e9 * (after.ru_utime + after.ru_stime - child.ru_utime - child.ru_stime)
        ),
        setup_wall_seconds=time.monotonic() - begin,
        new_games=0,
        scope="Binding checks, rule-only opening replay, specialist inference probes; not game costs; preparation excluded",
    )
    save(
        OUT
        / (
            "SETUP-"
            + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            + ".json"
        ),
        setup,
    )
    requested = set(selected or [c["id"] for c in plan["cells"]])
    if requested - {c["id"] for c in plan["cells"]}:
        raise RuleError("unknown155 cell")
    for cell in plan["cells"]:
        if cell["id"] not in requested:
            continue
        path = OUT / (cell["id"] + ".json")
        if path.exists():
            validate_resume(read(path), cell, plan, binding)
            continue
        if list(OUT.glob(cell["id"] + ".*")):
            raise RuleError("unreceipted155 attempt retained: " + cell["id"])
        print(json.dumps(protocols.run_one(cell)), flush=True)
    return summarize(plan)


def restore_probe(restored_repo, restored_run, output_dir=None, ambient_python=None):
    """Fresh process recommended: imports copied pyspiel; never binds the live driver."""
    return assets.probe_runtime155(
        Path(restored_repo),
        Path(restored_run),
        output_dir=output_dir,
        ambient_python=ambient_python,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "run", "summarize", "audit", "restore-probe"):
        group.add_argument("--" + name, action="store_true")
    parser.add_argument("--cell", action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--ambient-python")
    args = parser.parse_args(argv)
    if args.workers != 1:
        raise RuleError("frozen155 external panel allows one worker")
    if args.restore_probe:
        result = restore_probe(
            args.root, args.run_dir, args.output_dir, args.ambient_python
        )
        print(json.dumps(result), flush=True)
        if result["status"] != "IMPLEMENTATION_VERIFIED":
            raise SystemExit(1)
        return
    initialize()
    if args.prepare:
        result = prepare()
    elif args.run:
        result = run(args.cell)
    elif args.summarize:
        result = summarize(read(OUT / "PLAN.json"))
    else:
        result = audit(read(OUT / "PLAN.json"))
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in (
                    "receipts",
                    "by_engine_arm",
                    "locks",
                    "opening_evidence",
                    "openings",
                    "required_named_inputs",
                    "runtime_paths",
                    "cells",
                )
            }
        ),
        flush=True,
    )
    if args.audit and result["status"] != "PASS_SCOPED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
