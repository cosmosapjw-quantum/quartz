#!/usr/bin/env python3
"""Origin153 external diagnostics using immutable152 protocol implementations.

The private adapter owns153 paths, search validation and bindings. It never
changes152 source or writes to152 runs. Engine rules/scoring remain inherited.
"""

from pathlib import Path
import argparse
import copy
import datetime
import functools
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin153_demand_memory_run_20261204"
OUT = RUN / "external153"
BIN = RUN / "mcts_demo153"
OLD_D = ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204"
OLD_RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
OLD_PLAN = OLD_RUN / "external152/PLAN.json"
OLD_PANEL = OLD_RUN / "learning152/PANEL152.json"
HELPER_PATH = OLD_D / "external152.py"
CONTRACT = D / "EXECUTION_CONTRACT153.json"
RELEASE = D / "RELEASE153.json"
MODEL_SEED = 1535101
CAP = 16
PROTOCOL = "--state152"  # 153 arms share the existing typed server.
ARM_SEMANTICS = {
    "physical153": "physical153_root_inclusive_cap",
    "reinvest153": "reinvest153_demand_reconstruction_physical",
}
SPAWNED_OPPONENTS = {
    "Stockfish",
    "GNU Go",
    "MoHex",
    "Rapfi",
    "NN7_X1_policy",
    "Rapfi_NNUE_policy",
}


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
            raise RuntimeError(f"immutable153 artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def load_protocols():
    # Do not import/patch the globally shared external152 module.
    spec = importlib.util.spec_from_file_location(
        "_quartz_external153_protocols", HELPER_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocols = load_protocols()
RuleError = protocols.RuleError
LegacyNative = protocols.Native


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


def model_path(lane):
    return RUN / "learning153/models" / lane / str(MODEL_SEED) / "R.bin"


def integer(value, field):
    x = value.get(field)
    if type(x) is not int or x < 0:
        raise RuleError(f"missing/noninteger/negative153 count: {field}")
    return x


def validate_search(sr, state, arm, model):
    """Validate153's physical budget without altering152's logical contract."""
    if arm not in ARM_SEMANTICS:
        raise RuleError("external153 requires a supported arm")
    required = dict(
        arm=arm,
        arm_semantics=ARM_SEMANTICS[arm],
        requested_iters=CAP,
        physical_cap=CAP,
        logical_limit=2 * CAP,
    )
    for k, v in required.items():
        if sr.get(k) != v:
            raise RuleError(f"native153 {k}: {sr.get(k)!r} != {v!r}")
    n = integer(sr, "iterations")
    physical = integer(sr, "physical_budget_used")
    calls = integer(sr, "evaluator_calls")
    root = integer(sr, "root_evaluator_calls")
    iterations_calls = integer(sr, "iteration_evaluator_calls")
    if physical != calls or root + iterations_calls != calls:
        raise RuleError("root-inclusive153 physical accounting mismatch")
    if root > 1 or calls > CAP or n > 2 * CAP:
        raise RuleError("native153 physical or logical guard exceeded")
    if integer(sr, "work_tokens_used") != n or integer(sr, "root_visits") != n:
        raise RuleError("native153 fresh iteration/visit accounting mismatch")
    if sr.get("root_visits_delta", n) != n or sr.get("revalidation_forwards", 0) != 0:
        raise RuleError("native153 imported/revalidated work mismatch")
    if sr.get("n_actions") != state.get("n_actions"):
        raise RuleError("native153 action dimension changed")
    memory = sr.get("memory", {})
    for field in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        if memory.get(field) != 0:
            raise RuleError("native153 fresh/epoch invariant: " + field)
    if state.get("terminal"):
        if (
            n
            or calls
            or sr.get("stop_reason") != "native_terminal"
            or sr.get("chosen") is not None
            or sr.get("policy") != []
        ):
            raise RuleError(
                "native153 terminal must consume zero work and have no action"
            )
        return
    stop = "physical_evaluator_cap" if physical == CAP else "logical_safety_cap"
    if sr.get("stop_reason") != stop or (physical < CAP and n != 2 * CAP):
        raise RuleError("native153 unexplained stop or omitted work")
    fp = fingerprint(model)
    for key, expected in dict(
        model_path=str(model),
        model_bytes=fp["bytes"],
        model_digest=fp["fnv1a64"],
        model_digest_kind="fnv1a64_noncryptographic_bytes_index",
    ).items():
        if sr.get(key) != expected:
            raise RuleError("native153 loaded model identity mismatch: " + key)
    if fp["n_actions"] != state.get("n_actions"):
        raise RuleError("native153 fitted model action dimension mismatch")
    chosen = sr.get("chosen")
    if chosen is None or chosen != protocols.typed(
        state, move_id=chosen.get("move_id")
    ):
        raise RuleError("native153 chosen action is not the exact legal descriptor")
    policy = sr.get("policy")
    if not isinstance(policy, list) or not policy:
        raise RuleError("native153 missing policy")
    if any(
        type(x.get("visits")) is not int
        or x["visits"] < 0
        or not math.isfinite(float(x.get("prob", float("nan"))))
        or x["prob"] < 0
        for x in policy
    ):
        raise RuleError("native153 invalid policy mass/count")
    if (
        sum(x["visits"] for x in policy) != n
        or abs(sum(x["prob"] for x in policy) - 1) > 2e-5
    ):
        raise RuleError("native153 policy/fresh visits do not conserve mass")


class Native(LegacyNative):
    def search(self, arm, model, seed, deadline):
        before = None if self.state.get("terminal") else stat_identity(model)
        if before is not None:
            fingerprint(model)
        r = self.req(
            dict(
                cmd="search",
                session_id=self.state["session_id"],
                state_version=self.state["state_version"],
                arm=arm,
                iters=CAP,
                seed=seed,
                model_path=str(model),
            ),
            deadline,
        )
        if before is not None and stat_identity(model) != before:
            raise RuleError("native153 model changed during search")
        for k in (
            "config",
            "history",
            "history_digest",
            "current_player",
            "legal",
            "terminal",
            "state_version",
        ):
            if r.get(k) != self.state.get(k):
                raise RuleError("native153 search mutated state: " + k)
        validate_search(r["search"], self.state, arm, model)
        return r["search"]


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
                        seed=1537201 + i * 17,
                        max_plies=max_plies,
                        wall_seconds=240 if panel == "specialist" else 180,
                    )
                )
    return rows


def static_spec():
    return dict(
        schema="origin153_external_spec/v1",
        cells=cells(),
        core_games=68,
        specialist_games=8,
        native_arms=ARM_SEMANTICS,
        protocol=PROTOCOL,
        model_seed=MODEL_SEED,
        model_arm="R",
        native_physical_cap=CAP,
        native_logical_limit=2 * CAP,
        max_workers=1,
        model_scope="Same actual48-update R first-seed model for both native arms",
        opening_source=str(OLD_PLAN),
        learning_panel_source=str(OLD_PANEL),
        source_panel_relation="Reused152 heldout roots; not a fresh independent opening population",
        budgets=dict(
            Stockfish_nodes=512,
            GNU_level=1,
            GNU_seed=1527901,
            Rapfi_ms=100,
            Rapfi_threads=1,
            MoHex_max_games=128,
            MoHex_max_time_s=1,
            Pons_query_s=6,
            core_game_wall_s=180,
            specialist_game_wall_s=240,
        ),
        blockers=protocols.BLOCKED,
        interpretation="Finite external diagnostic; heterogeneous opponent budgets, reused openings and policy-only routes give no equal-compute or general strength claim.",
    )


def verify_locks(locks):
    for path, expected in locks.items():
        if not Path(path).is_file() or sha(path) != expected:
            raise RuleError("frozen153 input changed: " + path)


def asset_inventory():
    """Current bounded asset availability, with model aliases kept explicit."""
    rows = {}
    for name, old in protocols.ENG.items():
        path = Path(old["path"])
        digest = sha(path) if path.is_file() else None
        row = dict(
            path=str(path),
            exists=path.is_file(),
            executable=os.access(path, os.X_OK),
            sha256=digest,
            inherited_sha256=old["sha256"],
            matches_inherited=digest == old["sha256"],
            observation="file identity only; no new game or inference",
        )
        if name in ("NN7_41", "NN7_101", "NN7_211"):
            row.update(
                selection="available_unselected_model_variant",
                reason="Distinct frozen NN7 checkpoint, same policy engine route; selected NN7_X1 uses the preregistered76-cell panel",
            )
        elif name == "x1_model":
            row.update(
                selection="byte_alias_of_selected_NN7_X1", independent_engine=False
            )
        else:
            row["selection"] = "selected_runtime_or_asset"
        rows[name] = row
    return dict(
        scope="All15 inherited registry assets plus named PATH lookup; no claim of exhaustive filesystem discovery",
        assets=rows,
        path_lookup={
            name: shutil.which(name)
            for name in (
                "stockfish",
                "gnugo",
                "mohex",
                "rapfi",
                "pbrain-rapfi",
                "katago",
                "leelaz",
                "lc0",
                "fairy-stockfish",
            )
        },
        new_games=0,
        new_inferences=0,
    )


def source_binding(plan):
    return dict(
        source_path=str(Path(__file__).resolve()),
        source_sha256=plan["locks"][str(Path(__file__).resolve())],
        helper_path=str(HELPER_PATH),
        helper_sha256=plan["locks"][str(HELPER_PATH)],
        source_commit=plan["source_commit"],
        native_protocol=PROTOCOL,
    )


def verify_plan(plan):
    if plan["cells"] != cells() or plan["native_arms"] != ARM_SEMANTICS:
        raise RuleError("frozen153 design differs")
    verify_locks(plan["locks"])
    inherited = read(OLD_PLAN)
    if (
        plan["openings"] != inherited["openings"]
        or plan["opening_evidence"] != inherited["opening_evidence"]
    ):
        raise RuleError("frozen152 openings were changed")
    return source_binding(plan)


def prepare():
    """Freeze source/assets/openings; no games or native search are executed."""
    OUT.mkdir(parents=True, exist_ok=True)
    write_once(OUT / "SPEC.json", static_spec())
    target = OUT / "PLAN.json"
    if target.exists():
        plan = read(target)
        verify_plan(plan)
        return plan
    inherited = read(OLD_PLAN)
    if inherited.get("planned_games") != 76:
        raise RuleError("unexpected152 external panel")
    # All models arrive after actual fitting. The plan is frozen once the
    # native binary exists, but model-free SPEC can be prepared earlier.
    if not BIN.is_file():
        return dict(
            status="SPEC_READY_NATIVE_BUILD_PENDING",
            planned_games=76,
            new_games=0,
            new_native_searches=0,
        )
    inventory = asset_inventory()
    if not all(row["matches_inherited"] for row in inventory["assets"].values()):
        raise RuleError(
            "inherited asset identity/availability changed; no silent substitution"
        )
    locks = {
        str(p): sha(p)
        for p in (
            BIN,
            Path(__file__).resolve(),
            HELPER_PATH,
            OLD_D / "INVENTORY152.json",
            CONTRACT,
            OLD_PLAN,
            OLD_PANEL,
            OUT / "SPEC.json",
        )
    }
    for path, expected in inherited["locks"].items():
        if "quartz_origin152_adaptive_memory" not in path:
            if sha(path) != expected:
                raise RuleError("inherited engine/runtime asset changed: " + path)
            locks[path] = expected
    for relative in (
        "src/mcts/state152.rs",
        "src/mcts/memory152.rs",
        "src/mcts/memory153.rs",
        "src/mcts/hetero139_nn.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
        "quartz/models_torch.py",
        "quartz/training_catalog.py",
        "quartz/game_adapters.py",
    ):
        p = ROOT / relative
        locks[str(p)] = sha(p)
    locks.update(protocols.rapfi_runtime())
    plan = dict(
        schema="origin153_external_plan/v1",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        cells=cells(),
        planned_games=76,
        native_arms=ARM_SEMANTICS,
        openings=inherited["openings"],
        opening_evidence=inherited["opening_evidence"],
        inherited_opening_plan_sha256=sha(OLD_PLAN),
        learning_panel_sha256=sha(OLD_PANEL),
        opening_replay_required=True,
        locks=locks,
        blocked=protocols.BLOCKED,
        current_asset_inventory=inventory,
        rapfi_alias_coverage=inherited["rapfi_alias_coverage"],
        model_bindings="BINDINGS.json after all actual153 R fits are ready",
    )
    verify_plan(plan)
    write_once(target, plan)
    return plan


def check_fit(lane):
    model = model_path(lane)
    receipt = model.with_suffix(".fit.json")
    if not model.is_file() or not receipt.is_file():
        raise RuleError("actual153 model/fit missing: " + str(model))
    fit = read(receipt)
    fp = fingerprint(model)
    if fit.get("status") != "completed" or fit.get("updates") != 48:
        raise RuleError("actual153 completed48-update fit required")
    for key, expected in (("lane", lane), ("seed", MODEL_SEED), ("arm", "R")):
        if fit.get(key) != expected:
            raise RuleError("actual153 fit identity mismatch: " + key)
    if (
        fit.get("final_sha256") != fp["sha256"]
        or fit.get("initial_sha256") == fp["sha256"]
    ):
        raise RuleError("actual153 fit bytes unchanged or final SHA mismatch")
    if (
        not isinstance(fit.get("initial_sha256"), str)
        or len(fit["initial_sha256"]) != 64
    ):
        raise RuleError("actual153 initialization identity missing")
    if "model_path" in fit and Path(fit["model_path"]) != model:
        raise RuleError("actual153 fit model path mismatch")
    if fit.get("model_alias_init") is True:
        raise RuleError("actual153 fit aliases initialization")
    inputs = {
        "plan_sha256": D / "PLAN153.json",
        "teacher_sha256": RUN / "learning153/teachers" / (lane + ".json"),
        "initial_sha256": model.parent / "init.bin",
    }
    provenance = {}
    for key, path in inputs.items():
        if not path.is_file() or fit.get(key) != sha(path):
            raise RuleError("actual153 fit provenance mismatch: " + key)
        provenance[key] = dict(path=str(path), sha256=fit[key])
    return dict(
        path=str(model),
        **fp,
        fit_receipt=str(receipt),
        fit_receipt_sha256=sha(receipt),
        initial_sha256=fit["initial_sha256"],
        updates=48,
        provenance=provenance,
    )


def bind_models(plan):
    verify_plan(plan)
    models = {lane: check_fit(lane) for lane in plan["openings"]}
    for lane, model in models.items():
        if model["n_actions"] != plan["opening_evidence"][lane]["state"]["n_actions"]:
            raise RuleError("actual153 fitted model action dimension mismatch")
    binding = dict(
        schema="origin153_external_bindings/v1",
        plan_sha256=sha(OUT / "PLAN.json"),
        source_binding=source_binding(plan),
        models=models,
        blocked={},
        selection="fixed final R seed1535101; same bytes for both physical/reinvest arms",
    )
    write_once(OUT / "BINDINGS.json", binding)
    return binding


def verify_bindings(plan, binding):
    verify_plan(plan)
    if binding.get("plan_sha256") != sha(OUT / "PLAN.json") or binding.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("153 binding source/plan changed")
    if set(binding["models"]) != set(plan["openings"]) or binding.get("blocked"):
        raise RuleError("all frozen153 native model routes must be bound")
    for lane, model in binding["models"].items():
        if check_fit(lane) != model:
            raise RuleError("bound153 model/fit changed: " + lane)


def require_release():
    if not RELEASE.is_file():
        raise RuleError("C06 scientific release missing: " + str(RELEASE))
    release = read(RELEASE)
    if (
        release.get("external_games") is not True
        or release.get("scientific_data") is not True
    ):
        raise RuleError("C06 external scientific release is not granted")
    if not BIN.is_file() or release.get("binary_sha256") != sha(BIN):
        raise RuleError("released153 binary SHA mismatch")
    head = release.get("code_head")
    if not isinstance(head, str) or len(head) != 40:
        raise RuleError("C06 release code_head missing")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", head, "HEAD"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return release


def replay_openings(plan):
    path = OUT / "OPENING_REPLAY153.json"
    if path.exists():
        old = read(path)
        if (
            old["plan_sha256"] != sha(OUT / "PLAN.json")
            or old.get("status") != "VERIFIED"
        ):
            raise RuleError("153 opening replay receipt mismatch")
        return old
    if list(OUT.glob("replay_*.native.jsonl*")):
        raise RuleError("unreceipted153 opening replay retained; no silent overwrite")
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
                    raise RuleError(f"153 frozen opening replay mismatch: {lane}/{key}")
            if any(x["cmd"] == "search" for x in n.operations):
                raise RuleError("opening replay performed native search")
        except BaseException as error:
            write_once(
                path,
                dict(
                    schema="origin153_external_opening_replay/v1",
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
            raise RuleError("153 opening replay native process failed")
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
        schema="origin153_external_opening_replay/v1",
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
        value["schema"] = value["schema"].replace("152", "153")
        value["adapter_source_sha256"] = sha(__file__)
        value["protocol_source_sha256"] = sha(HELPER_PATH)
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        value["native_contract"] = (
            "root-inclusive physical<=16; logical<=32; fresh statistics"
        )
        value["same_opening_population_as152"] = True
    return value


def adapter_save(path, value):
    save(path, adapted(value))


def adapter_write_once(path, value):
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        # Mutate the inherited runner's record too, so its returned status and
        # WDL cannot disagree with the durable receipt after this downgrade.
        enforce_process_exits(value)
    write_once(path, adapted(value))


def configure_protocols():
    # Only this newly loaded private namespace is configured.152 functions in
    # other modules and all source files retain their original contracts.
    protocols.ROOT, protocols.RUN, protocols.OUT, protocols.BIN = ROOT, RUN, OUT, BIN
    protocols.D = OUT / "protocol_receipts"
    protocols.PY = ROOT / "venv/bin/python"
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


configure_protocols()


def validate_resume(record, cell, plan, binding):
    if record.get("cell") != cell or record.get("plan_sha256") != sha(
        OUT / "PLAN.json"
    ):
        raise RuleError("existing153 receipt has a different cell/plan")
    if record.get("binding_sha256") != sha(OUT / "BINDINGS.json") or record.get(
        "source_binding"
    ) != source_binding(plan):
        raise RuleError("existing153 receipt has a different binding/source")
    if record.get("binary_sha256") != plan["locks"][str(BIN)]:
        raise RuleError("existing153 receipt has a different native binary")
    if record.get("model_sha256") != binding["models"][cell["lane"]]["sha256"]:
        raise RuleError("existing153 receipt has a different actual model")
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
        raise RuleError("incomplete/unknown153 receipt retained; do not silently retry")
    if status in unscored and value is not None:
        raise RuleError("153 failed/censored/blocked/void game cannot be scored")
    if status in scored:
        if type(value) not in (int, float) or value not in (-1, 0, 1):
            raise RuleError("153 scored game requires a valid WDL")
        if process_exit_issues(record):
            raise RuleError("153 scored game requires clean process exits")
    if (
        status == "TERMINAL_GNU_ADJUDICATED"
        and record.get("adjudication", {}).get("board_agreement") is not True
    ):
        raise RuleError("153 GNU score requires exact terminal board agreement")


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
    verify_plan(plan)
    binding_path = OUT / "BINDINGS.json"
    if binding_path.exists():
        binding = read(binding_path)
        verify_bindings(plan, binding)
        for cell in plan["cells"]:
            path = OUT / (cell["id"] + ".json")
            if path.exists():
                validate_resume(read(path), cell, plan, binding)
    elif any((OUT / (c["id"] + ".json")).exists() for c in plan["cells"]):
        raise RuleError("153 receipts exist without immutable model bindings")
    report = protocols.summarize(plan)
    report = adapted(report)
    report.update(
        priority_score=0,
        source_panel_is_reused=True,
        source_panel_sha256=sha(OLD_PLAN),
        native_budget_contract=static_spec()["native_arms"],
        raw_receipt_identity_rule="Each semantic cell ID maps to its immutable JSON SHA in receipts",
        interpretation=static_spec()["interpretation"],
    )
    started = sum(
        bool(read(r["path"]).get("native_operations")) for r in report["receipts"]
    )
    report.update(
        actual_game_processes_started=started,
        planned_receipts=len(plan["cells"]),
        actual_game_coverage_complete=started == len(plan["cells"]),
        executed_scope="immutable per-cell receipts, including unscored failures and blocked routes; actual starts reported separately",
    )
    save(OUT / "SUMMARY.json", report)
    return report


def run(selected=None):
    release = require_release()
    plan = prepare()
    if "locks" not in plan:
        raise RuleError("native153 plan is not ready")
    start_wall, start_cpu = time.monotonic(), time.process_time_ns()
    binding = bind_models(plan)
    verify_bindings(plan, binding)
    replay = replay_openings(plan)
    if not (OUT / "SPECIALIST_PROBES.json").exists() and list(
        OUT.glob("probe_*.jsonl*")
    ):
        raise RuleError(
            "unreceipted153 specialist probes retained; no silent overwrite"
        )
    probes = protocols.probe_specialists()
    if probes["plan_sha256"] != sha(OUT / "PLAN.json"):
        raise RuleError("specialist probe plan mismatch")
    for engine, result in probes["results"].items():
        if result.get("status") == "READY" and result.get("native_exitcode") != 0:
            raise RuleError("specialist native probe failed: " + engine)
    setup = dict(
        schema="origin153_external_setup/v1",
        release=release,
        release_sha256=sha(RELEASE),
        plan_sha256=sha(OUT / "PLAN.json"),
        binding_sha256=sha(OUT / "BINDINGS.json"),
        replay_sha256=sha(OUT / "OPENING_REPLAY153.json"),
        setup_parent_cpu_ns=time.process_time_ns() - start_cpu,
        setup_wall_seconds=time.monotonic() - start_wall,
        setup_cpu_scope="Parent Python process only; excludes native/probe child process CPU; not an all-in CPU total",
        measurement_interval="Immediately before bind_models through opening replay and specialist probes; prior release/plan preparation excluded",
        semantics="Model fingerprint/cache setup, binding checks and mechanical/protocol probes; separate from actual game costs",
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
        raise RuleError("unknown153 requested cell")
    for cell in plan["cells"]:
        if cell["id"] not in requested:
            continue
        path = OUT / (cell["id"] + ".json")
        if path.exists():
            validate_resume(read(path), cell, plan, binding)
            continue
        if list(OUT.glob(cell["id"] + ".*")):
            raise RuleError("unreceipted153 attempt preserved: " + cell["id"])
        print(json.dumps(protocols.run_one(cell)), flush=True)
    verify_bindings(plan, binding)
    return summarize(plan)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ("prepare", "run", "summarize", "audit"):
        group.add_argument("--" + name, action="store_true")
    parser.add_argument("--cell", action="append")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers != 1:
        raise RuleError("frozen153 external panel allows one worker")
    if args.prepare:
        result = prepare()
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in (
                        "status",
                        "planned_games",
                        "new_games",
                        "new_native_searches",
                    )
                    if k in result
                }
            )
        )
    elif args.run:
        result = run(args.cell)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("receipts", "by_engine_arm")
                }
            )
        )
    elif args.summarize:
        result = summarize(read(OUT / "PLAN.json"))
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("receipts", "by_engine_arm")
                }
            )
        )
    else:
        result = protocols.audit()
        print(json.dumps({k: v for k, v in result.items() if k != "receipts"}))
        if result["status"] != "PASS_SCOPED":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
