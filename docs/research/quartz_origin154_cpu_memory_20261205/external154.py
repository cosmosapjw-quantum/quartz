#!/usr/bin/env python3
"""Origin154 external panel: CPU stopping, paid admission, frozen153 evaluators.

The immutable152 protocol/game loop is privately bound to verified copied assets.
No original asset paths are used at runtime. Diagnostic probes are not games.
"""

from pathlib import Path
import argparse, collections, copy, datetime, functools, hashlib, importlib.util
import json, math, os, resource, subprocess, sys, time
import asset_snapshot154 as assets

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin154_cpu_memory_run_20261205"
OUT = RUN / "external154"
BIN = RUN / "mcts_demo154"
OLD_D = ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204"
HELPER_PATH = OLD_D / "external152.py"
OLD_PLAN = RUN / "frozen153/inputs/PLAN152.json"
OLD_PANEL = RUN / "frozen153/inputs/PANEL152.json"
CONTRACT = D / "EXECUTION_CONTRACT154.json"
RELEASE = D / "RELEASE154.json"
MODEL_MANIFEST = D / "FROZEN_MODELS154.json"
MODEL_SEED, CAP, PHYSICAL_CAP, LOGICAL_LIMIT = 1535101, 16, 4096, 256
PROTOCOL = "--state152"
ARM_SEMANTICS = {
    "cpu_fresh154": "cpu154_fresh_exact_history",
    "cpu_gate154": "cpu154_paid_client_gate_exact_demand_memory",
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
            raise RuntimeError(f"immutable154 artifact differs: {path}")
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
        raise RuleError(f"missing/noninteger/negative154 count: {field}")
    return x


def model_path(lane):
    return driver.frozen_model(lane)


def initialize():
    global protocols, driver
    if protocols is not None:
        return
    import research154

    driver = research154
    if driver.ROOT != ROOT or driver.RUN != RUN:
        raise RuleError("driver154 root/RUN binding mismatch")
    protocols, manifest, paths = assets.configured_protocols(ROOT, RUN, OUT)
    protocols.RuleError = RuleError
    assets.load_runtime_pyspiel(paths)
    configure_protocols()


def validate_search(sr, state, arm, model):
    if arm not in ARM_SEMANTICS:
        raise RuleError("unsupported154 external arm")
    for key, expected in dict(
        arm=arm,
        arm_semantics=ARM_SEMANTICS[arm],
        requested_iters=PHYSICAL_CAP,
        physical_cap=PHYSICAL_CAP,
        logical_limit=LOGICAL_LIMIT,
        cpu_budget_ns=driver.cpu_budget(state["lane"], CAP),
    ).items():
        if sr.get(key) != expected:
            raise RuleError("native154 contract mismatch: " + key)
    n = integer(sr, "iterations")
    p = integer(sr, "physical_budget_used")
    if p != integer(sr, "evaluator_calls") or p != integer(
        sr, "root_evaluator_calls"
    ) + integer(sr, "iteration_evaluator_calls"):
        raise RuleError("native154 root-inclusive accounting mismatch")
    if p > PHYSICAL_CAP or n > LOGICAL_LIMIT or sr["root_evaluator_calls"] > 1:
        raise RuleError("native154 safety cap exceeded")
    if integer(sr, "root_visits") != n or integer(sr, "work_tokens_used") != n:
        raise RuleError("native154 fresh work count mismatch")
    for key in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        if sr.get("memory", {}).get(key) != 0:
            raise RuleError("native154 memory epoch/fresh invariant: " + key)
    if (
        sr.get("revalidation_forwards") != 0
        or sr.get("n_actions") != state["n_actions"]
    ):
        raise RuleError("native154 action/forward contract mismatch")
    if state["terminal"]:
        if (
            p
            or n
            or sr.get("stop_reason") != "native_terminal"
            or sr.get("chosen") is not None
            or sr.get("policy") != []
        ):
            raise RuleError("terminal154 work/action contract mismatch")
        return
    used = integer(sr, "cpu_used_at_stop_ns")
    budget = sr["cpu_budget_ns"]
    cpu = used >= budget
    physical = p == PHYSICAL_CAP
    logical = n == LOGICAL_LIMIT
    if not (cpu or physical or logical):
        raise RuleError("native154 stopped without a met condition")
    expected = (
        ("cpu_budget_root_minimum" if n == 0 else "cpu_budget_exhausted")
        if cpu
        else ("physical_safety_cap" if physical else "logical_safety_cap")
    )
    if (
        sr.get("stop_reason") != expected
        or sr.get("cpu_clock") != "CLOCK_PROCESS_CPUTIME_ID"
    ):
        raise RuleError("native154 stop precedence/clock mismatch")
    for key, value in (
        ("cpu_condition_met", cpu),
        ("physical_condition_met", physical),
        ("logical_condition_met", logical),
    ):
        if sr.get(key) is not value:
            raise RuleError("native154 stop flag mismatch: " + key)
    over = integer(sr, "cpu_threshold_overrun_ns")
    final = integer(sr, "final_completed_quantum_cpu_ns")
    if over != max(0, used - budget) or (cpu and n and over > final):
        raise RuleError("native154 CPU quantum overrun mismatch")
    if integer(sr, "max_completed_quantum_cpu_ns") < final:
        raise RuleError("native154 quantum maximum mismatch")
    for key in ("post_stop_cpu_ns", "initialization_cpu_ns"):
        integer(sr, key)
    if sr.get("cpu_exhausted_before_simulation") is not (cpu and n == 0):
        raise RuleError("native154 root minimum flag mismatch")
    fp = fingerprint(model)
    for key, value in dict(
        model_path=str(model),
        model_digest=fp["fnv1a64"],
        model_bytes=fp["bytes"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
    ).items():
        if sr.get(key) != value:
            raise RuleError("native154 loaded model identity mismatch: " + key)
    if fp["n_actions"] != state["n_actions"]:
        raise RuleError("native154 model action dimension mismatch")
    chosen = sr.get("chosen")
    if not isinstance(chosen, dict) or chosen != protocols.typed(
        state, move_id=chosen.get("move_id")
    ):
        raise RuleError("native154 chosen descriptor differs from typed legal action")
    policy = sr.get("policy")
    if not isinstance(policy, list) or not policy:
        raise RuleError("native154 missing normalized policy")
    for row in policy:
        if (
            type(row.get("visits")) is not int
            or row["visits"] < 0
            or not isinstance(row.get("prob"), (int, float))
            or not math.isfinite(row["prob"])
            or row["prob"] < 0
        ):
            raise RuleError("native154 invalid policy count/mass")
    if (
        sum(x["visits"] for x in policy) != n
        or abs(sum(x["prob"] for x in policy) - 1) > 2e-5
    ):
        raise RuleError("native154 policy mass/fresh visits do not conserve")
    gate = sr.get("gate_decision")
    if arm == "cpu_fresh154":
        if gate is not None or sr.get("memory_admit") is not False:
            raise RuleError("fresh154 must disable demand memory")
    else:
        if not isinstance(gate, dict) or type(gate.get("memory_admit")) is not bool:
            raise RuleError("gate154 decision receipt missing")
        if (
            gate.get("force_off") is not False
            or sr.get("memory_admit") is not gate["memory_admit"]
        ):
            raise RuleError("gate154 native/client admission mismatch")
        if gate.get("gate_sha256") != sha(RUN / "gate154/GATE154.json"):
            raise RuleError("gate154 weight identity changed")
        for key in ("client_cpu_ns", "load_cpu_ns", "prediction_cpu_ns"):
            integer(gate, key)
        if not math.isfinite(gate.get("score_cpu_ns", float("nan"))) or gate[
            "memory_admit"
        ] != (gate["score_cpu_ns"] > 0):
            raise RuleError("gate154 threshold mismatch")
    if sr["memory"].get("memory_admit") is not sr.get("memory_admit"):
        raise RuleError("gate154 memory receipt mismatch")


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
    """Only interface adaptation; resource enforcement remains in research154."""

    def __init__(self, log):
        self.inner = driver.Native(log)
        self.p = NativeProcessView(self)
        self._operations = []
        self.life = None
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
        return self.inner.open(lane, history, features=features, deadline=deadline)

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
        self._sync()
        return result

    def close(self):
        try:
            self.life = self.inner.close()
            return self.life
        finally:
            self._sync()


def cells():
    rows = []
    configs = [(lane, engine, "core") for lane, engine in protocols.LANE_ENGINE.items()]
    configs += [
        ("gomoku7", "NN7_X1_policy", "specialist"),
        ("rapfi15", "Rapfi_NNUE_policy", "specialist"),
    ]
    for i, (lane, engine, panel) in enumerate(configs):
        max_plies = (
            225
            if lane.startswith(("gomoku", "rapfi"))
            else 9
            if lane == "tictactoe"
            else 42
            if lane == "gravity_connect4"
            else 25
            if lane == "hex5"
            else 128
            if lane.startswith("go")
            else 120
        )
        for own_first in (True, False):
            for arm in ARM_SEMANTICS:
                rows.append(
                    dict(
                        id=f"{panel}_{lane}_{'first' if own_first else 'second'}_{arm}",
                        lane=lane,
                        engine=engine,
                        panel=panel,
                        own_first=own_first,
                        arm=arm,
                        native_cap=CAP,
                        seed=1547201 + i * 17,
                        max_plies=max_plies,
                        wall_seconds=240 if panel == "specialist" else 180,
                    )
                )
    return rows


def static_spec():
    return dict(
        schema="origin154_external_spec/v1",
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
        model_arm="historical153_R",
        cpu_budget_rule="max(1000,round(calibration154 lane median fresh32 stop CPU*16/32))",
        model_scope="Same immutable completed153 R evaluator for both CPU arms; no new external-specific fitting",
        opening_source=str(OLD_PLAN),
        learning_panel_source=str(OLD_PANEL),
        source_panel_relation="Reused152/153 heldout roots with inherited train/semantic/feature alias exclusions",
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
        asset_scope="15 named assets; variants and aliases are not extra engine routes",
        interpretation="Finite external diagnostic; heterogeneous opponent budgets, reused openings and policy-only routes. CPU threshold is not a hard all-in CPU bound; no general equal-compute strength claim.",
    )


def verify_locks(locks):
    for path, expected in locks.items():
        if not Path(path).is_file() or sha(path) != expected:
            raise RuleError("frozen154 input changed: " + path)


def source_binding(plan):
    return dict(
        source_path=str(Path(__file__).resolve()),
        source_sha256=plan["locks"][str(Path(__file__).resolve())],
        helper_path=str(HELPER_PATH),
        helper_sha256=plan["locks"][str(HELPER_PATH)],
        driver_sha256=plan["locks"][str(D / "research154.py")],
        source_commit=plan["source_commit"],
        native_protocol=PROTOCOL,
        root_plan_sha256=plan["root_plan_sha256"],
        asset_manifest_sha256=plan["asset_manifest_sha256"],
    )


def verify_plan(plan):
    if plan["cells"] != cells() or plan["native_arms"] != ARM_SEMANTICS:
        raise RuleError("frozen154 external design differs")
    verify_locks(plan["locks"])
    old = read(OLD_PLAN)
    if (
        plan["openings"] != old["openings"]
        or plan["opening_evidence"] != old["opening_evidence"]
    ):
        raise RuleError("frozen152 openings changed")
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
    old = read(OLD_PLAN)
    if old.get("planned_games") != 76:
        raise RuleError("unexpected frozen external panel")
    manifest, paths = assets.runtime_paths(RUN)
    if sha(RUN / assets.MANIFEST_REL) != sha(D / "ASSET_BACKUP154.json"):
        raise RuleError("docs/RUN asset manifest mismatch")
    repair = read(D / "MOHEX_REPAIR154.json")
    if repair.get("status") != "IMPLEMENTATION_VERIFIED" or repair.get(
        "parameters"
    ) != {"perform_pre_search": False, "use_root_data": False}:
        raise RuleError("verified MoHex repair receipt missing")
    lockfiles = [
        BIN,
        Path(__file__).resolve(),
        HELPER_PATH,
        D / "asset_snapshot154.py",
        D / "research154.py",
        D / "gate154.py",
        D / "common154.py",
        OLD_D / "learning152.py",
        OLD_D / "INVENTORY152.json",
        CONTRACT,
        D / "NUMERICS154.md",
        D / "PLAN154.json",
        MODEL_MANIFEST,
        D / "MOHEX_REPAIR154.json",
        D / "ASSET_BACKUP154.json",
        RUN / assets.MANIFEST_REL,
        RUN / "gate154/GATE154.json",
        driver.BUDGET,
        OLD_PLAN,
        OLD_PANEL,
        OUT / "SPEC.json",
    ]
    lockfiles += [
        ROOT / q
        for q in (
            "src/mcts/state152.rs",
            "src/mcts/memory152.rs",
            "src/mcts/memory153.rs",
            "src/mcts/memory154.rs",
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
        schema="origin154_external_plan/v1",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cells=cells(),
        planned_games=76,
        native_arms=ARM_SEMANTICS,
        openings=old["openings"],
        opening_evidence=old["opening_evidence"],
        inherited_opening_plan_sha256=sha(OLD_PLAN),
        learning_panel_sha256=sha(OLD_PANEL),
        opening_replay_required=True,
        root_plan_sha256=sha(D / "PLAN154.json"),
        asset_manifest_sha256=sha(RUN / assets.MANIFEST_REL),
        locks=locks,
        blocked=protocols.BLOCKED,
        rapfi_alias_coverage=old["rapfi_alias_coverage"],
        model_bindings="BINDINGS.json; immutable153 fit provenance and current154 copied bytes",
        native_cpu_budgets_ns={
            lane: driver.cpu_budget(lane, CAP) for lane in old["openings"]
        },
        mohex_repair_sha256=sha(D / "MOHEX_REPAIR154.json"),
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
        str(model) != entry["R"]["path"]
        or fp["sha256"] != entry["R"]["sha256"]
        or fp["bytes"] != entry["R"]["bytes"]
    ):
        raise RuleError("copied153 model differs from154 manifest")
    proof = entry["provenance"]
    receipt = RUN / "frozen_provenance153" / lane / "R.fit.json"
    if (
        str(receipt) != proof["R.fit.json"]["path"]
        or sha(receipt) != proof["R.fit.json"]["sha256"]
    ):
        raise RuleError("copied153 fit receipt differs from154 manifest")
    fit = read(receipt)
    for key, value in (
        ("status", "completed"),
        ("updates", 48),
        ("lane", lane),
        ("seed", MODEL_SEED),
        ("arm", "R"),
    ):
        if fit.get(key) != value:
            raise RuleError("historical153 fit identity mismatch: " + key)
    if (
        fit.get("final_sha256") != fp["sha256"]
        or fit.get("initial_sha256") == fp["sha256"]
        or fit.get("model_alias_init") is True
    ):
        raise RuleError("historical153 changed-weight/final identity mismatch")
    if "model_path" in fit and fit["model_path"] != entry["R"]["source"]:
        raise RuleError("historical153 original model path mismatch")
    inputs = {
        "plan_sha256": (RUN / "frozen_provenance153/PLAN153.json", manifest["plan"]),
        "teacher_sha256": (
            RUN / "frozen_provenance153" / lane / "teachers.json",
            proof["teachers.json"],
        ),
        "initial_sha256": (
            RUN / "frozen_provenance153" / lane / "init.bin",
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
            raise RuleError("historical153 fit provenance mismatch: " + key)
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
            raise RuleError("frozen153 model action dimension mismatch")
    binding = dict(
        schema="origin154_external_bindings/v1",
        plan_sha256=sha(OUT / "PLAN.json"),
        source_binding=source_binding(plan),
        models=models,
        blocked={},
        selection="same frozen actual153 R seed1535101 evaluator for fresh/gate CPU arms; no154 learning credit",
    )
    write_once(OUT / "BINDINGS.json", binding)
    return binding


def verify_bindings(plan, binding):
    verify_plan(plan)
    if binding.get("plan_sha256") != sha(OUT / "PLAN.json") or binding.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("154 binding source/plan mismatch")
    if set(binding["models"]) != set(plan["openings"]) or binding.get("blocked"):
        raise RuleError("all frozen154 routes must be bound")
    for lane, model in binding["models"].items():
        if check_fit(lane) != model:
            raise RuleError("bound154 model/provenance changed: " + lane)


def require_release():
    initialize()
    driver.guard(require_release=True)
    return read(RELEASE)


def replay_openings(plan):
    path = OUT / "OPENING_REPLAY154.json"
    if path.exists():
        old = read(path)
        if (
            old["plan_sha256"] != sha(OUT / "PLAN.json")
            or old.get("status") != "VERIFIED"
        ):
            raise RuleError("154 opening replay receipt mismatch")
        return old
    if list(OUT.glob("replay_*.native.jsonl*")):
        raise RuleError("unreceipted154 opening replay retained; no silent overwrite")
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
                    raise RuleError(f"154 frozen opening replay mismatch: {lane}/{key}")
            if any(x["cmd"] == "search" for x in n.operations):
                raise RuleError("opening replay performed native search")
        except BaseException as error:
            write_once(
                path,
                dict(
                    schema="origin154_external_opening_replay/v1",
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
            raise RuleError("154 opening replay native process failed")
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
        schema="origin154_external_opening_replay/v1",
        status="VERIFIED",
        plan_sha256=sha(OUT / "PLAN.json"),
        lanes=len(rows),
        rows=rows,
        new_games=0,
        new_native_searches=0,
        scope="Exact native replay of inherited heldout history/config/legal/features; not new opening selection",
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
        value["schema"] = value["schema"].replace("152", "154")
        value["adapter_source_sha256"] = sha(__file__)
        value["protocol_source_sha256"] = sha(HELPER_PATH)
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        value["native_contract"] = (
            "lane-calibrated CPU threshold; root-inclusive physical<=4096; logical<=256; quantum overshoot explicit"
        )
        value["same_opening_population_as152"] = True
        value["native_process_cost_scope"] = (
            "wait4 lifetime of this native child; gate inference is in parent CPU"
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
        value["answered_gate_client_cpu_ns"] = sum(
            g["client_cpu_ns"] for g in gates if g is not None
        )
        value["gate_cost_scope"] = (
            "Nested diagnostic within runner_process_cpu_ns; do not add twice. Failed pre-response inference may have no returned gate receipt."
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
        raise RuleError("existing154 receipt has a different cell/plan")
    if record.get("binding_sha256") != sha(OUT / "BINDINGS.json") or record.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("existing154 receipt has a different binding/source")
    if record.get("binary_sha256") != plan["locks"][str(BIN)]:
        raise RuleError("existing154 receipt has a different native binary")
    if record.get("model_sha256") != binding["models"][cell["lane"]]["sha256"]:
        raise RuleError("existing154 receipt has a different actual model")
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
        raise RuleError("incomplete/unknown154 receipt retained; do not silently retry")
    if status in unscored and value is not None:
        raise RuleError("154 failed/censored/blocked/void game cannot be scored")
    if status in scored:
        if type(value) not in (int, float) or value not in (-1, 0, 1):
            raise RuleError("154 scored game requires a valid WDL")
        if process_exit_issues(record):
            raise RuleError("154 scored game requires clean process exits")
        first = record.get("cell", {}).get("own_first")
        sign = record.get("native_player_sign")
        if (
            type(first) is not bool
            or type(sign) is not int
            or sign != (1 if first else -1)
        ):
            raise RuleError("154 native player sign differs from frozen color")
        state = record.get("final_native_state", {})
        if status == "EXTERNAL_RESIGNATION":
            if (
                value != 1
                or record.get("resignation_player") != -sign
                or state.get("current_player") != -sign
                or state.get("terminal") is not False
            ):
                raise RuleError("154 resignation outcome/player/state mismatch")
        else:
            outcome = state.get("outcome_first")
            if (
                state.get("terminal") is not True
                or type(outcome) not in (int, float)
                or outcome not in (-1, 0, 1)
            ):
                raise RuleError(
                    "154 scored terminal receipt lacks a valid terminal native outcome"
                )
            if state.get("metadata", {}).get("japanese_cycle_void"):
                raise RuleError("154 Japanese cycle void cannot be scored")
            if status == "TERMINAL_GNU_ADJUDICATED":
                adjudication = record.get("adjudication", {})
                declared = adjudication.get("outcome_first")
                if (
                    type(declared) not in (int, float)
                    or declared not in (-1, 0, 1)
                    or value != declared * sign
                ):
                    raise RuleError("154 GNU outcome perspective mismatch")
                if record.get("native_raw_wdl") != outcome * sign or record.get(
                    "score_disagreement"
                ) is not (declared != outcome):
                    raise RuleError(
                        "154 GNU/native score disagreement provenance mismatch"
                    )
            elif value != outcome * sign:
                raise RuleError("154 native terminal outcome perspective mismatch")
            if status == "TERMINAL_NATIVE_AND_OPENSPIEL":
                referee = record.get("referee", {})
                if (
                    referee.get("terminal") is not True
                    or referee.get("returns") != [outcome, -outcome]
                    or referee.get("full_transcript_legal_player_agreed") is not True
                ):
                    raise RuleError("154 OpenSpiel terminal outcome parity mismatch")
    if (
        status == "TERMINAL_GNU_ADJUDICATED"
        and record.get("adjudication", {}).get("board_agreement") is not True
    ):
        raise RuleError("154 GNU score requires exact terminal board agreement")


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
        source_panel_is_reused=True,
        source_panel_sha256=sha(OLD_PLAN),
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
    save(D / "EXTERNAL_RESULTS154.json", report)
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
            for operation in row.get("native_operations", []):
                response = operation["receipt"]
                command = operation["cmd"]
                if not response.get("ok"):
                    continue
                if command in ("open", "step", "inspect"):
                    state = response
                elif command == "search":
                    if state is None:
                        raise RuleError("search lacks preceding native state")
                    validate_search(
                        response["search"], state, cell["arm"], model_path(cell["lane"])
                    )
                    searches += 1
            if row.get("native_process_started") and not row.get(
                "native_process_lifetime"
            ):
                raise RuleError("native lifetime missing")
        except Exception as error:
            errors.append(dict(id=cell["id"], error=repr(error)))
        receipts.append(dict(id=cell["id"], path=str(path), sha256=sha(path)))
    report = dict(
        schema="origin154_external_audit/v1",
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
    save(OUT / "AUDIT154.json", report)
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
        raise RuleError("unreceipted154 specialist probe retained")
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
        schema="origin154_external_setup/v1",
        release=release,
        release_sha256=sha(RELEASE),
        plan_sha256=sha(OUT / "PLAN.json"),
        binding_sha256=sha(OUT / "BINDINGS.json"),
        replay_sha256=sha(OUT / "OPENING_REPLAY154.json"),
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
        raise RuleError("unknown154 cell")
    for cell in plan["cells"]:
        if cell["id"] not in requested:
            continue
        path = OUT / (cell["id"] + ".json")
        if path.exists():
            validate_resume(read(path), cell, plan, binding)
            continue
        if list(OUT.glob(cell["id"] + ".*")):
            raise RuleError("unreceipted154 attempt retained: " + cell["id"])
        print(json.dumps(protocols.run_one(cell)), flush=True)
    return summarize(plan)


def restore_probe(restored_repo, restored_run, output_dir=None, ambient_python=None):
    """Fresh process recommended: imports copied pyspiel; never binds the live driver."""
    return assets.probe_runtime154(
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
        raise RuleError("frozen154 external panel allows one worker")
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
