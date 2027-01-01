#!/usr/bin/env python3
"""Origin158 current F/J students, common F deployment, copied external assets.

The verified Origin152 game/rule loop is used without changing its source.
Separate immutable label bindings prevent inherited M or G/T semantics leaking
into this experiment. Calibration probes are never credited as games.
"""

from pathlib import Path
import argparse, collections, copy, ctypes, datetime, functools, hashlib, importlib.util
import json, math, os, resource, select, statistics, subprocess, sys, time, traceback

import research158 as driver
from engine_io158 import (
    BudgetExceeded,
    WholeBudget,
    completed_record,
    identity,
    invocation,
    read,
    seal,
    write,
    sha,
)

D, ROOT, RUN, DATA = driver.D, driver.ROOT, driver.RUN, driver.DATA

sys.path.insert(
    0, str(ROOT / "docs/research/quartz_origin156_amortized_memory_20261205")
)
import asset_snapshot156 as assets

OUT = RUN / "external158"
BIN = driver.BINARY
PANEL = driver.OUT / "PANEL158.json"
HELPER = ROOT / "docs/research/quartz_origin152_adaptive_memory_20261204/external152.py"
MODEL_SEED = 1585101
LABELS = ("F", "J")
ARM = "cpu_fresh156"
PHYSICAL_CAP = LOGICAL_LIMIT = 4096
MAX_CPU_NS = 100_000_000
ORACLES = {"Pons", "OpenSpiel"}
SPAWNED_OPPONENTS = {
    "Stockfish",
    "GNU Go",
    "MoHex",
    "Rapfi",
    "NN7_X1_policy",
    "Rapfi_NNUE_policy",
}
PROTOCOL = "--state152"
MODULES = {}
NATIVES = {}
ACTIVE = None
ACTIVE_CELL = None
ACTIVE_BUDGET = None
CALIBRATION = None


class RuleError(RuntimeError):
    pass


def once(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuleError("immutable158 external artifact differs: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def check(condition, message):
    if not condition:
        raise RuleError(message)


def key(lane, engine):
    return lane + "|" + engine


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((r.ru_utime + r.ru_stime) * 1e9)


def task_cpu(pid):
    """Linux task runtime in ns; exited threads make an interval incomplete."""
    rows = {}
    try:
        for path in Path(f"/proc/{pid}/task").glob("*/schedstat"):
            rows[int(path.parent.name)] = int(path.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return rows or None


def task_delta(before, after):
    if before is None or after is None or not set(before) <= set(after):
        return None
    values = [value - before.get(tid, 0) for tid, value in after.items()]
    return sum(values) if all(value >= 0 for value in values) else None


def process_clock_ns(pid):
    """Whole Linux thread-group CPU, including terminated worker contributions."""
    try:
        function = ctypes.CDLL(None).clock_getcpuclockid
        function.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int))
        function.restype = ctypes.c_int
        clock = ctypes.c_int()
        error = function(int(pid), ctypes.byref(clock))
        if error:
            return None, dict(error_code=error, api="clock_getcpuclockid")
        return time.clock_gettime_ns(clock.value), dict(
            clock_id=clock.value, api="clock_getcpuclockid/clock_gettime_ns"
        )
    except (AttributeError, OSError, ValueError) as error:
        return None, dict(error=repr(error), api="clock_getcpuclockid/clock_gettime_ns")


def measured(engine, call, process=None):
    if ACTIVE_BUDGET is not None:
        if process is not None:
            ACTIVE_BUDGET.watch(process)
        check_budget()
    w0 = time.perf_counter_ns()
    c0 = time.process_time_ns()
    child0 = child_cpu()
    before = task_cpu(process.pid) if process is not None else None
    clock_before, clock_info_before = (
        process_clock_ns(process.pid) if process is not None else (None, None)
    )
    try:
        action, receipt = call()
    except BaseException as error:
        if ACTIVE_CELL is not None:
            failed_clock, failed_clock_info = (
                process_clock_ns(process.pid) if process is not None else (None, None)
            )
            failed_cpu = (
                failed_clock - clock_before
                if clock_before is not None
                and failed_clock is not None
                and failed_clock >= clock_before
                else None
            )
            event = dict(
                engine=engine,
                status="FAILED_QUERY",
                error=repr(error),
                wall_ns=time.perf_counter_ns() - w0,
                process_cpu_ns=failed_cpu,
                process_clock=failed_clock_info,
                schedstat_proxy_cpu_ns=task_delta(before, task_cpu(process.pid))
                if process is not None
                else None,
                runner_process_cpu_ns=time.process_time_ns() - c0,
                child_process_cpu_ns=child_cpu() - child0,
            )
            with (ACTIVE / "FAILED_QUERIES158.jsonl").open("a") as f:
                f.write(
                    json.dumps(dict(cell=ACTIVE_CELL, **event), sort_keys=True) + "\n"
                )
        raise
    receipt = dict(receipt)
    if process is not None:
        after = task_cpu(process.pid)
        clock_after, clock_info_after = process_clock_ns(process.pid)
        value = (
            clock_after - clock_before
            if clock_before is not None
            and clock_after is not None
            and clock_after >= clock_before
            else None
        )
        method = "clock_getcpuclockid(pid)/clock_gettime_ns whole thread-group process CPU delta"
        detail = dict(
            pid=process.pid,
            process_clock_before=clock_info_before,
            process_clock_after=clock_info_after,
            threads_before=before,
            threads_after=after,
            schedstat_proxy_cpu_ns=task_delta(before, after),
            schedstat_proxy_complete=False,
            schedstat_limitation="Threads born and terminated between snapshots may be absent; never used to award matched-compute status.",
        )
    elif engine == "Pons":
        value = child_cpu() - child0
        method = "RUSAGE_CHILDREN delta for this completed exact-solver child; includes startup"
        detail = {}
    else:
        value = time.process_time_ns() - c0
        method = "runner CLOCK_PROCESS_CPUTIME_ID delta for complete in-process exact minimax"
        detail = {}
    receipt["compute158"] = dict(
        status="MEASURED" if value is not None else "UNKNOWN",
        process_cpu_ns=value,
        wall_ns=time.perf_counter_ns() - w0,
        method=method,
        runner_process_cpu_ns=time.process_time_ns() - c0,
        scope="one opponent decision; excludes persistent process startup",
        oracle_unbounded=engine in ORACLES,
        **detail,
    )
    if engine == "NN7_X1_policy":
        receipt["compute158"]["reported_inference_cpu_ns"] = receipt.get(
            "operation_process_cpu_ns"
        )
    if engine == "Rapfi":
        receipt["inherited_requested_ms"] = receipt.pop("requested_ms", None)
        receipt["requested_ms"] = 10
    return action, receipt


def check_budget():
    if ACTIVE_BUDGET is None:
        return None
    for module_value, _, _ in MODULES.values():
        for lines in tuple(module_value.LIVE_LINES):
            ACTIVE_BUDGET.watch(lines.p)
    return ACTIVE_BUDGET.check()


def seal_logs(directory):
    receipts = []
    for pattern in ("*.jsonl", "*.jsonl.stderr"):
        for path in sorted(Path(directory).glob(pattern)):
            value = seal(path)
            if value is not None:
                receipts.append(value)
    return receipts


def module(label):
    """A private immutable152 helper module per binding namespace."""
    global ACTIVE
    ACTIVE = OUT / label
    if label in MODULES:
        return MODULES[label][0]
    p, manifest, paths = assets.configured_protocols(
        ROOT, DATA, ACTIVE, ambient_python=str(ROOT / "venv/bin/python")
    )
    assets.load_runtime_pyspiel(paths)
    p.RuleError = RuleError
    p.ROOT, p.RUN, p.OUT, p.BIN = ROOT, RUN, ACTIVE, BIN
    p.D = ACTIVE / "protocol_receipts"
    p.Native = Native
    p.ARM_SEMANTICS = {ARM: "common F deployment for current origin158 F/J student"}
    p.MODEL_SEED = MODEL_SEED
    p.model_path = lambda lane: driver.model(lane, MODEL_SEED, label)
    p.write_once = adapter_write_once
    p.save = lambda path, value: write(path, adapt(value))
    p.verify_plan_locks = verify_subplan
    p.verify_bindings = verify_bindings
    p.active_source_binding = source_binding
    p.static_spec = specification

    old_gtp, old_fish, old_rapfi = p.GTP, p.Fish, p.Rapfi

    class SmallGTP(old_gtp):
        def __init__(self, engine, lane, log, deadline):
            super().__init__(engine, lane, log, deadline)
            if engine == "MoHex":
                self.cmd("param_mohex max_games 16", deadline)
                self.cmd("param_mohex max_time 0.025", deadline)

        def move(self, side, deadline):
            return measured(
                self.engine,
                lambda: super(SmallGTP, self).move(side, deadline),
                self.p.p,
            )

    class SmallFish(old_fish):
        def move(self, deadline):
            def query():
                self.p.send(
                    "position fen "
                    + self.fen
                    + (" moves " + " ".join(self.moves) if self.moves else "")
                )
                self.p.send("go nodes 128")
                out = self.p.until(lambda s: s.startswith("bestmove "), deadline)
                return out[-1].split()[1], {"raw": out, "nodes_requested": 128}

            return measured("Stockfish", query, self.p.p)

    class SmallRapfi(old_rapfi):
        def __init__(self, lane, log, deadline):
            super().__init__(lane, log, deadline)
            self.p.send("INFO timeout_turn 10")

        def move(self, history, deadline):
            return measured(
                "Rapfi",
                lambda: super(SmallRapfi, self).move(history, deadline),
                self.p.p,
            )

    def wrap_specialist(base, engine):
        class Timed(base):
            def move(self, state, deadline):
                return measured(
                    engine, lambda: super(Timed, self).move(state, deadline), self.p.p
                )

        return Timed

    p.GTP, p.Fish, p.Rapfi = SmallGTP, SmallFish, SmallRapfi
    p.NN7Policy = wrap_specialist(p.NN7Policy, "NN7_X1_policy")
    p.NNUEPolicy = wrap_specialist(p.NNUEPolicy, "Rapfi_NNUE_policy")
    old_pons, old_ttt = p.pons_move, p.ttt_best
    p.pons_move = lambda history, deadline, log: measured(
        "Pons", lambda: old_pons(history, deadline, log)
    )
    p.ttt_best = lambda state: measured("OpenSpiel", lambda: old_ttt(state))
    MODULES[label] = (p, manifest, paths)
    return p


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
    """Only common F, model-only binding; driver156 performs full receipt checks."""

    def __init__(self, log):
        self.inner = driver.Native(log)
        if ACTIVE_BUDGET is not None:
            ACTIVE_BUDGET.watch(self.inner.p)
        self.p = NativeProcessView(self)
        self.life = None
        self._operations = []
        NATIVES[str(Path(log))] = self

    @property
    def state(self):
        return self.inner.state

    @property
    def pending(self):
        return self.inner.pending

    def sync(self):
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
        self.sync()
        return self._operations

    def open(self, lane, history, deadline, features=False):
        return self.inner.open(lane, history, features=features, deadline=deadline)

    def step(self, move_id, deadline):
        return self.inner.step(move_id, deadline=deadline)

    def req(self, request, deadline):
        return self.inner.request(request, deadline)

    def search(self, arm, model, seed, deadline):
        check_budget()
        check(
            arm == ARM and ACTIVE_CELL is not None,
            "external158 requires common F and active frozen cell",
        )
        c = ACTIVE_CELL
        check(
            Path(model) == driver.model(c["lane"], MODEL_SEED, c["student_label"]),
            "external158 current student path mismatch",
        )
        target = CALIBRATION["routes"][key(c["lane"], c["engine"])][
            "native_cpu_budget_ns"
        ]
        result = self.inner.search(
            ARM,
            model,
            iters=16,
            seed=seed,
            deadline=deadline,
            resource="cpu",
            cpu_budget_ns=target,
            logical_limit=LOGICAL_LIMIT,
            physical_cap=PHYSICAL_CAP,
            include_scores=False,
            binding_scope="model",
        )
        ctl = result["controller156"]
        check(
            ctl["model_bound"] and not ctl["gate_bound"] and not ctl["memory_admit"],
            "F model-only binding or no-memory invariant failed",
        )
        check(
            not ctl["controller_applicable"]
            and not ctl["trace_updated"]
            and result["gate_decision"] is None,
            "inherited gate/trace semantics contaminated current F deployment",
        )
        check(
            result["client_model_identity"]["sha256"] == sha(model),
            "current student search byte identity changed",
        )
        self.sync()
        return result

    def close(self):
        try:
            self.life = self.inner.close()
            return self.life
        finally:
            self.sync()


def routes():
    global ACTIVE
    before = ACTIVE
    p = module("calibration")
    ACTIVE = before
    return [(lane, engine, "core") for lane, engine in p.LANE_ENGINE.items()] + [
        ("gomoku7", "NN7_X1_policy", "specialist"),
        ("rapfi15", "Rapfi_NNUE_policy", "specialist"),
    ]


def cells():
    rows = []
    for ordinal, (lane, engine, panel) in enumerate(routes()):
        cap = driver.ply_cap(lane)
        for first in (True, False):
            for label in LABELS:
                rows.append(
                    dict(
                        id=f"{panel}_{lane}_{'first' if first else 'second'}_{label}",
                        lane=lane,
                        engine=engine,
                        panel=panel,
                        student_label=label,
                        model_seed=MODEL_SEED,
                        own_first=first,
                        arm=ARM,
                        seed=driver.seed("external", lane, engine),
                        max_plies=cap,
                        wall_seconds=60,
                        whole_cpu_ns=10_000_000_000,
                        native_cap=16,
                    )
                )
    check(
        len(rows) == 76 and len({r["id"] for r in rows}) == 76,
        "external158 19x2x2 coverage",
    )
    return rows


def specification():
    return dict(
        schema="origin158_external_spec/v1",
        cells=cells(),
        starts=76,
        model_seed=MODEL_SEED,
        student_labels=list(LABELS),
        deployment=ARM,
        binding="current actual origin158 fixed final48 model; no external-specific fitting or heldout selection",
        opening="fresh origin158 play[0], shared across students and reversed colors",
        calibration="first two calibration roots, fixed retained F model for native timing; no play outcome used",
        native_budget="clipped median measured opponent decision CPU, 1000..100000000 ns; oracle/failure fallback lane nominal16",
        physical_cap=PHYSICAL_CAP,
        logical_limit=LOGICAL_LIMIT,
        matched_compute_band=[0.8, 1.25],
        whole_cpu_ns=10_000_000_000,
        wall_seconds=60,
        completed_query_overrun="retained; caps checked before nextdecision",
        budgets=dict(
            Stockfish_nodes=128,
            GNU_level=1,
            GNU_seed=1527901,
            Rapfi_ms=10,
            Rapfi_threads=1,
            MoHex_max_games=16,
            MoHex_max_time_s=0.025,
            MoHex_threads=1,
            MoHex_perform_pre_search=False,
            MoHex_use_root_data=False,
            Pons_query_s=6,
        ),
        scoring="inherited152 typed legality, full OpenSpiel referee, GNU terminal board parity/adjudication; failures/censor unknown",
        interpretation="Finite 76-start heterogeneous diagnostic; actual compute is measured, not assumed equal; no general strength claim",
        independent_engine_count="8 routes; specialist/search and ISA/model aliases are not 8 independent algorithm families",
    )


def locks_check(locks):
    for path, digest in locks.items():
        check(
            Path(path).is_file() and sha(path) == digest,
            "external158 frozen input changed: " + path,
        )


def prepare_inputs():
    driver.guard()
    path = OUT / "INPUTS158.json"
    if path.exists():
        value = read(path)
        locks_check(value["locks"])
        return value
    p = module("calibration")
    _, manifest, paths = MODULES["calibration"]
    files = [
        Path(__file__),
        HELPER,
        Path(assets.__file__),
        ROOT
        / "docs/research/quartz_origin154_cpu_memory_20261205/asset_snapshot154.py",
        ROOT
        / "docs/research/quartz_origin154_cpu_memory_20261205/MOHEX_REPAIR154.json",
        ROOT
        / "docs/research/quartz_consolidation_20261205/consolidation_runtime156.py",
        BIN,
        driver.PLAN,
        driver.INPUTS,
        driver.CONTRACT,
        driver.BUDGET,
        PANEL,
        DATA / assets.MANIFEST_REL,
        D / "research158.py",
        D / "fit158.py",
        D / "engine_io158.py",
        Path(driver.R0.__file__),
        Path(driver.L.__file__),
        ROOT
        / "docs/research/quartz_origin152_adaptive_memory_20261204/INVENTORY152.json",
        ROOT / "quartz/models_torch.py",
        ROOT / "quartz/training_catalog.py",
        ROOT / "quartz/game_adapters.py",
    ]
    files += list(paths.values())
    files += [driver.frozen_model(lane) for lane, _, _ in routes()]
    for lane, _, _ in routes():
        for label in LABELS:
            identity = check_fit(lane, label)
            files.extend(
                Path(identity[q])
                for q in (
                    "path",
                    "fit_receipt",
                    "teacher_path",
                    "initial_path",
                    "mixture_path",
                    "target_path",
                )
            )
    repair = read(
        ROOT / "docs/research/quartz_origin154_cpu_memory_20261205/MOHEX_REPAIR154.json"
    )
    check(
        repair.get("status") == "IMPLEMENTATION_VERIFIED"
        and repair.get("parameters")
        == {"perform_pre_search": False, "use_root_data": False},
        "verified MoHex repair identity missing",
    )
    value = dict(
        schema="origin158_external_inputs/v1",
        created_utc=utc(),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        locks={str(path): sha(path) for path in files},
        runtime_paths={name: str(path) for name, path in paths.items()},
        runtime_sha256={name: sha(path) for name, path in paths.items()},
        asset_manifest_sha256=sha(DATA / assets.MANIFEST_REL),
        root_plan_sha256=sha(driver.PLAN),
        required_named_inputs=manifest["required_named_inputs"],
        spec=specification(),
        environment=dict(
            python=sys.version,
            executable=sys.executable,
            python_executable_sha256=sha(Path(sys.executable).resolve()),
            cpu_clock=time.get_clock_info("process_time").implementation,
            os_shared_libraries="ambient; not bundled",
        ),
    )
    once(path, value)
    return value


def check_fit(lane, label):
    model = driver.model(lane, MODEL_SEED, label)
    receipt = model.with_suffix(".fit.json")
    fit = read(receipt)
    driver.validate_fit(fit)
    for field, value in dict(
        schema="origin158_fit/v1",
        status="completed",
        lane=lane,
        seed=MODEL_SEED,
        arm=label,
        updates=48,
        selection="fixed_final48",
        teacher=label,
        model_path=str(model),
    ).items():
        check(
            fit.get(field) == value,
            "external158 current fit identity: " + lane + "/" + label + "/" + field,
        )
    raw = model.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    check(raw[:8] == b"QZ139MLP" and len(raw) >= 20, "external158 model header")
    teacher = driver.teacher_path(lane)
    initial = driver.model(lane, MODEL_SEED, "init")
    mixture = driver.OUT / "mixtures" / lane / "mixture.json"
    targets = driver.OUT / "mixtures" / lane / "targets.npz"
    for field, path in (
        ("plan_sha256", driver.PLAN),
        ("teacher_sha256", teacher),
        ("initial_sha256", initial),
    ):
        check(fit[field] == sha(path), "external158 current fit provenance: " + field)
    check(
        fit["final_sha256"] == digest
        and fit["initial_sha256"] != digest
        and fit["changed_parameters"] > 0
        and fit["parameter_delta_l2"] > 0,
        "external158 model was not actually trained",
    )
    return dict(
        path=str(model),
        sha256=digest,
        bytes=len(raw),
        n_actions=int.from_bytes(raw[16:20], "little"),
        fit_receipt=str(receipt),
        fit_receipt_sha256=sha(receipt),
        teacher_path=str(teacher),
        teacher_sha256=sha(teacher),
        initial_path=str(initial),
        initial_sha256=sha(initial),
        updates=48,
        student_label=label,
        mixture_path=str(mixture),
        mixture_sha256=sha(mixture),
        target_path=str(targets),
        target_sha256=sha(targets),
    )


def calibration_probe(lane, engine, ordinal):
    p = module("calibration")
    root = driver.roots(lane, "calibration")[ordinal]
    ident = lane + "-" + engine.replace(" ", "_") + "-" + str(ordinal)
    base = ACTIVE / ident
    record = dict(
        lane=lane,
        engine=engine,
        root_id=root["id"],
        history=root["history"],
        status="RUNNING",
        new_games=0,
    )
    native = opponent = None
    deadline = time.monotonic() + 60
    try:
        native = driver.Native(base.with_suffix(".native.jsonl"))
        initial = native.open(lane, [], features=True, deadline=deadline)
        initial_fen = initial.get("metadata", {}).get("fen")
        wires = []
        for action in root["history"]:
            wires.append(p.typed(native.state, move_id=action)["wire"])
            native.step(action, deadline=deadline, features=True)
        driver.L.same_state(native.state, root["state"])
        state = native.state
        ref = None
        if lane in ("tictactoe", "gravity_connect4", "hex5"):
            ref = p.spiel_game(lane).new_initial_state()
            for action in root["history"]:
                ref.apply_action(action)
            p.check_referee(ref, state)
        if engine in ("GNU Go", "MoHex"):
            opponent = p.GTP(engine, lane, base.with_suffix(".gtp.jsonl"), deadline)
            for i, action in enumerate(root["history"]):
                opponent.play(action, 1 if i % 2 == 0 else -1, deadline)
            action, receipt = opponent.move(state["current_player"], deadline)
            check(
                action is not None,
                "calibration external resignation has no legal decision",
            )
            p.typed(state, move_id=action)
        elif engine == "Stockfish":
            opponent = p.Fish(
                lane, initial_fen, base.with_suffix(".uci.jsonl"), deadline
            )
            opponent.moves = wires
            action, receipt = opponent.move(deadline)
            p.typed(state, wire=action)
        elif engine == "Rapfi":
            opponent = p.Rapfi(lane, base.with_suffix(".rapfi.jsonl"), deadline)
            action, receipt = opponent.move(root["history"], deadline)
            p.typed(state, move_id=action)
        elif engine in ("NN7_X1_policy", "Rapfi_NNUE_policy"):
            cls = p.NN7Policy if engine == "NN7_X1_policy" else p.NNUEPolicy
            opponent = cls(base.with_suffix(".specialist.jsonl"), deadline)
            action, receipt = opponent.move(state, deadline)
            p.typed(state, move_id=action)
        elif engine == "Pons":
            action, receipt = p.pons_move(
                root["history"], deadline, base.with_suffix(".pons.jsonl")
            )
            p.typed(state, move_id=action)
            check(
                sorted(
                    i for i, v in enumerate(receipt["distance_scores"]) if v != -1000
                )
                == sorted(m["move_id"] for m in state["legal"]),
                "Pons calibration legal columns",
            )
        else:
            action, receipt = p.ttt_best(ref)
            p.typed(state, move_id=action)
        measured_ns = receipt["compute158"]["process_cpu_ns"]
        target = (
            driver.cpu_budget(lane, 16)
            if engine in ORACLES or measured_ns is None
            else max(1000, min(MAX_CPU_NS, measured_ns))
        )
        sr = native.search(
            ARM,
            driver.frozen_model(lane),
            16,
            driver.seed("external-calibration", lane, engine, ordinal),
            deadline=deadline,
            resource="cpu",
            cpu_budget_ns=target,
            logical_limit=LOGICAL_LIMIT,
            physical_cap=PHYSICAL_CAP,
            binding_scope="model",
        )
        record.update(
            status="VERIFIED",
            opponent_receipt=receipt,
            opponent_action=action,
            native_search=sr,
            native_model_sha256=sha(driver.frozen_model(lane)),
            native_cpu_target_ns=target,
            ratio=(
                sr["operation_process_cpu_ns"] / measured_ns if measured_ns else None
            ),
        )
    except Exception as error:
        record.update(
            status="FAILED", error=repr(error), traceback=traceback.format_exc()
        )
    finally:
        if opponent is not None:
            try:
                record["external_exitcode"] = opponent.close()
            except Exception as error:
                record["external_close_error"] = repr(error)
        if native is not None:
            try:
                record["native_process"] = native.close()
            except Exception as error:
                record["native_close_error"] = repr(error)
        orphaned = []
        for proc in tuple(p.LIVE_LINES):
            try:
                code = proc.close(None)
            except Exception as error:
                code = repr(error)
            orphaned.append(dict(argv=proc.argv, exitcode=code))
        if orphaned:
            record["constructor_cleanup"] = orphaned
        if record["status"] == "VERIFIED" and (
            record.get("native_process", {}).get("exit_code") != 0
            or record.get("external_exitcode") not in (None, 0)
            or "external_close_error" in record
        ):
            record.update(status="FAILED", error="calibration process exit not clean")
    return record


def calibrate(inputs):
    global CALIBRATION, ACTIVE_CELL
    target = OUT / "CALIBRATION158.json"
    if target.exists():
        CALIBRATION = read(target)
        check(
            CALIBRATION["inputs_sha256"] == sha(OUT / "INPUTS158.json"),
            "external158 calibration input identity",
        )
        return CALIBRATION
    locks_check(inputs["locks"])
    entries = {}
    for lane, engine, _ in routes():
        records = []
        for ordinal in range(2):
            path = (
                OUT
                / "calibration"
                / f"{lane}-{engine.replace(' ', '_')}-{ordinal}.json"
            )
            if path.exists():
                record = read(path)
            else:
                record = calibration_probe(lane, engine, ordinal)
                record["inputs_sha256"] = sha(OUT / "INPUTS158.json")
                record["sealed_protocol_logs"] = seal_logs(OUT / "calibration")
                once(path, record)
            check(
                record["inputs_sha256"] == sha(OUT / "INPUTS158.json"),
                "external158 calibration row source",
            )
            records.append(record)
        values = [
            r["opponent_receipt"]["compute158"]["process_cpu_ns"]
            for r in records
            if r["status"] == "VERIFIED"
            and r["opponent_receipt"]["compute158"]["process_cpu_ns"] is not None
        ]
        estimate = round(statistics.median(values)) if values else None
        target_ns = (
            driver.cpu_budget(lane, 16)
            if engine in ORACLES or estimate is None
            else max(1000, min(MAX_CPU_NS, estimate))
        )
        entries[key(lane, engine)] = dict(
            lane=lane,
            engine=engine,
            records=records,
            measured_opponent_median_cpu_ns=estimate,
            native_cpu_budget_ns=target_ns,
            native_cpu_budget_clipped=estimate is not None
            and engine not in ORACLES
            and target_ns != estimate,
            status="CALIBRATED" if len(values) == 2 else "PARTIAL_OR_UNAVAILABLE",
            oracle_unbounded=engine in ORACLES,
        )
        print(
            "EXTERNAL158_CALIBRATED",
            lane,
            engine,
            target_ns,
            entries[key(lane, engine)]["status"],
            flush=True,
        )
    CALIBRATION = dict(
        schema="origin158_external_calibration/v1",
        inputs_sha256=sha(OUT / "INPUTS158.json"),
        routes=entries,
        used_play_outcomes=False,
        new_games=0,
        rule=specification()["native_budget"],
    )
    once(target, CALIBRATION)
    return CALIBRATION


def source_binding(plan):
    return dict(
        source_path=str(Path(__file__)),
        source_sha256=plan["locks"][str(Path(__file__))],
        helper_path=str(HELPER),
        helper_sha256=plan["locks"][str(HELPER)],
        source_commit=plan["source_commit"],
        native_protocol=PROTOCOL,
        inputs_sha256=plan["inputs_sha256"],
        calibration_sha256=plan["calibration_sha256"],
    )


def verify_subplan(plan):
    locks_check(plan["locks"])
    label = plan["student_label"]
    check(
        plan["cells"] == [c for c in cells() if c["student_label"] == label],
        "external158 subplan cell identity",
    )
    check(
        plan["inputs_sha256"] == sha(OUT / "INPUTS158.json")
        and plan["calibration_sha256"] == sha(OUT / "CALIBRATION158.json"),
        "external158 frozen calibration/source",
    )
    for lane, root in plan["opening_evidence"].items():
        check(
            root == driver.roots(lane, "play")[0]
            and plan["openings"][lane] == root["history"],
            "external158 fresh play[0] identity",
        )
    return source_binding(plan)


def verify_bindings(plan, binding):
    verify_subplan(plan)
    check(
        binding["plan_sha256"] == sha(OUT / plan["student_label"] / "PLAN.json")
        and binding["source_binding"] == source_binding(plan),
        "external158 student plan binding",
    )
    check(
        not binding["blocked"] and set(binding["models"]) == set(plan["openings"]),
        "external158 missing model",
    )
    for lane, identity in binding["models"].items():
        check(
            identity == check_fit(lane, plan["student_label"]),
            "external158 current student changed",
        )


def prepare():
    inputs = prepare_inputs()
    calibrate(inputs)
    openings = {
        lane: copy.deepcopy(driver.roots(lane, "play")[0]) for lane, _, _ in routes()
    }
    for lane, root in openings.items():
        check(
            not root["state"]["terminal"]
            and not root.get("initial_options", {})
            and root["state"]["history"] == root["history"],
            "external158 nondefault/terminal opening",
        )
    result = {}
    all_cells = cells()
    for label in LABELS:
        p = module(label)
        plan = dict(
            schema="origin158_external_plan/v1",
            student_label=label,
            source_commit=inputs["source_commit"],
            inputs_sha256=sha(OUT / "INPUTS158.json"),
            calibration_sha256=sha(OUT / "CALIBRATION158.json"),
            cells=[c for c in all_cells if c["student_label"] == label],
            planned_games=38,
            openings={lane: r["history"] for lane, r in openings.items()},
            opening_evidence=openings,
            locks=inputs["locks"],
            blocked={
                lane: reason for lane, reason in p.BLOCKED.items() if lane != "gomoku7"
            },
            opening_source="fresh158 play[0]",
            native_arms=p.ARM_SEMANTICS,
        )
        once(OUT / label / "PLAN.json", plan)
        binding = dict(
            schema="origin158_external_bindings/v1",
            plan_sha256=sha(OUT / label / "PLAN.json"),
            source_binding=source_binding(plan),
            models={lane: check_fit(lane, label) for lane in openings},
            blocked={},
            selection="current origin158 "
            + label
            + " teacher student, seed1585101 fixed final48; common F deployment",
        )
        once(OUT / label / "BINDINGS.json", binding)
        verify_bindings(plan, binding)
        result[label] = (plan, binding)
    once(
        OUT / "PLAN158.json",
        dict(
            schema="origin158_external_panel/v1",
            cells=all_cells,
            starts=76,
            inputs_sha256=sha(OUT / "INPUTS158.json"),
            calibration_sha256=sha(OUT / "CALIBRATION158.json"),
            student_plans={
                label: dict(
                    plan_sha256=sha(OUT / label / "PLAN.json"),
                    binding_sha256=sha(OUT / label / "BINDINGS.json"),
                )
                for label in LABELS
            },
        ),
    )
    return result


def adapt(value):
    value = copy.deepcopy(value)
    if (
        isinstance(value, dict)
        and isinstance(value.get("schema"), str)
        and "152" in value["schema"]
    ):
        value["inherited_protocol_schema"] = value["schema"]
        value["schema"] = value["schema"].replace("152", "158")
        value["adapter_source_sha256"] = sha(__file__)
        value["protocol_source_sha256"] = sha(HELPER)
    return value


def compute_summary(record):
    native = [
        o["receipt"]["search"]
        for o in record.get("native_operations", [])
        if o["cmd"] == "search" and isinstance(o["receipt"].get("search"), dict)
    ]
    # A resignation is an answered external decision without a played move.
    ext = [
        m["receipt"].get("compute158")
        for m in record.get("moves", [])
        if not m["native_turn"]
    ]
    if record.get("resignation_receipt") is not None:
        ext.append(record["resignation_receipt"].get("compute158"))
    nvals = [s.get("operation_process_cpu_ns") for s in native]
    evals = [r.get("process_cpu_ns") if isinstance(r, dict) else None for r in ext]
    complete = (
        all(type(v) is int and v >= 0 for v in nvals + evals)
        and len(ext) == record.get("external_decision_count")
        and not record.get("unreceipted_native_request")
        and record.get("external_decision_attempts")
        == record.get("external_decision_count")
    )
    mean_n = (
        statistics.mean(nvals) if nvals and all(v is not None for v in nvals) else None
    )
    mean_e = (
        statistics.mean(evals) if evals and all(v is not None for v in evals) else None
    )
    ratio = (
        mean_n / mean_e
        if mean_n is not None and mean_e is not None and mean_e > 0
        else None
    )
    oracle = record["cell"]["engine"] in ORACLES
    classification = (
        "UNBOUNDED_ORACLE"
        if oracle
        else "UNKNOWN"
        if not complete or ratio is None
        else "MEASURED_IN_BAND"
        if 0.8 <= ratio <= 1.25
        else "MEASURED_OUTSIDE_BAND"
    )
    return dict(
        native_answered_searches=len(native),
        external_answered_decisions=len(ext),
        complete=complete,
        native_mean_search_cpu_ns=mean_n,
        external_mean_decision_cpu_ns=mean_e,
        native_to_external_mean_cpu_ratio=ratio,
        matched_band=[0.8, 1.25],
        classification=classification,
        native_cpu_target_ns=CALIBRATION["routes"][
            key(record["cell"]["lane"], record["cell"]["engine"])
        ]["native_cpu_budget_ns"],
        native_total_search_cpu_ns=sum(nvals)
        if all(v is not None for v in nvals)
        else None,
        external_total_decision_cpu_ns=sum(evals)
        if all(v is not None for v in evals)
        else None,
        scope="Per-decision process CPU; native complete search operation versus opponent request runtime. Model binding/startup separate.",
        claim="Band is a measured compute diagnostic, not evidence of population strength or matching every encountered position.",
    )


def process_exit_issues(record):
    issues = []
    if record.get("native_exitcode") != 0 or "native_close_error" in record:
        issues.append("native exit not clean")
    if (
        record["cell"]["engine"] in SPAWNED_OPPONENTS
        and record.get("external_exitcode") != 0
    ):
        issues.append("opponent exit not clean")
    if "external_close_error" in record:
        issues.append("opponent close exception")
    return issues


def validate_outcome(record):
    scored = {
        "TERMINAL_NATIVE",
        "TERMINAL_NATIVE_AND_OPENSPIEL",
        "TERMINAL_GNU_ADJUDICATED",
        "EXTERNAL_RESIGNATION",
    }
    unknown = {
        "BLOCKED_MODEL",
        "BLOCKED_ROUTE",
        "CENSORED_PLY",
        "CENSORED_WALL",
        "CENSORED_CPU",
        "NATIVE_JAPANESE_CYCLE_VOID",
        "RULE_INCOMPATIBLE",
        "EXECUTION_FAILED",
    }
    status, value = record["status"], record["native_wdl"]
    check(status in scored | unknown, "external158 incomplete/unknown status")
    if status in unknown:
        check(value is None, "external158 failure/censor cannot be scored")
        return
    check(
        type(value) in (int, float)
        and value in (-1, 0, 1)
        and not process_exit_issues(record),
        "external158 invalid WDL/process",
    )
    sign = 1 if record["cell"]["own_first"] else -1
    state = record["final_native_state"]
    check(record["native_player_sign"] == sign, "external158 perspective")
    if status == "EXTERNAL_RESIGNATION":
        check(
            value == 1
            and record["resignation_player"] == -sign
            and state["current_player"] == -sign
            and not state["terminal"],
            "external158 resignation authority",
        )
        return
    outcome = state["outcome_first"]
    check(
        state["terminal"]
        and outcome in (-1, 0, 1)
        and not state["metadata"].get("japanese_cycle_void"),
        "external158 terminal authority",
    )
    if status == "TERMINAL_GNU_ADJUDICATED":
        adj = record["adjudication"]
        check(
            adj.get("board_agreement") is True
            and adj["outcome_first"] in (-1, 0, 1)
            and value == adj["outcome_first"] * sign
            and record["native_raw_wdl"] == outcome * sign
            and record["score_disagreement"] == (adj["outcome_first"] != outcome),
            "external158 GNU board/score authority",
        )
    else:
        check(value == outcome * sign, "external158 native terminal perspective")
    if status == "TERMINAL_NATIVE_AND_OPENSPIEL":
        ref = record["referee"]
        check(
            ref["terminal"]
            and ref["returns"] == [outcome, -outcome]
            and ref["full_transcript_legal_player_agreed"],
            "external158 OpenSpiel referee authority",
        )


def adapter_write_once(path, value):
    value = adapt(value)
    if isinstance(value, dict) and "cell" in value and "native_wdl" in value:
        instance = NATIVES.get(str(ACTIVE / (value["cell"]["id"] + ".native.jsonl")))
        value["native_process_started"] = instance is not None
        value["native_process_lifetime"] = instance.life if instance else None
        value["native_pid"] = instance.inner.p.pid if instance else None
        if ACTIVE_BUDGET is not None:
            if ACTIVE_BUDGET.stop and ACTIVE_BUDGET.stop["reason"] == "whole_cpu_limit":
                value.update(
                    status="CENSORED_CPU",
                    native_wdl=None,
                    classification="runtime_budget",
                    budget_stop=ACTIVE_BUDGET.stop,
                )
                MODULES[value["cell"]["student_label"]][0].finalize_counts(value)
            try:
                value["whole_budget158"] = ACTIVE_BUDGET.snapshot()
            except (OSError, ValueError) as error:
                value.update(
                    status="EXECUTION_FAILED",
                    native_wdl=None,
                    classification="process_cpu_clock_unavailable",
                    whole_budget158=ACTIVE_BUDGET.last,
                    budget_clock_error=repr(error),
                )
                MODULES[value["cell"]["student_label"]][0].finalize_counts(value)
        issues = process_exit_issues(value)
        if issues and value["native_wdl"] is not None:
            value.update(
                preclose_status=value["status"],
                preclose_wdl=value["native_wdl"],
                status="EXECUTION_FAILED",
                native_wdl=None,
                classification="ambiguous_process_exit",
                process_exit_issues=issues,
            )
            MODULES[value["cell"]["student_label"]][0].finalize_counts(value)
        validate_outcome(value)
        value["compute158"] = compute_summary(value)
        value["student_label"] = value["cell"]["student_label"]
        value["deployment"] = ARM
        lane = value["cell"]["lane"]
        value["paired_student_models"] = {
            label: identity(driver.model(lane, MODEL_SEED, label)) for label in LABELS
        }
        value["nullalias"] = (
            value["paired_student_models"]["F"]["sha256"]
            == value["paired_student_models"]["J"]["sha256"]
        )
        value["interpretation"] = (
            "external diagnostic; byteidentical F/J students yield no nonnull transfer credit"
        )
        value["whole_game_cost_scope"] = (
            "runner process CPU plus RUSAGE_CHILDREN delta, including both players and startup; nested search/process values are non-additive"
        )
        value["opening_population"] = "fresh origin158 play[0]"
    once(path, value)


def validate_resume(record, cell, plan, binding):
    directory = OUT / cell["student_label"]
    check(
        record["cell"] == cell
        and record["plan_sha256"] == sha(directory / "PLAN.json"),
        "external158 resumed cell/plan",
    )
    check(
        record["binding_sha256"] == sha(directory / "BINDINGS.json")
        and record["source_binding"] == source_binding(plan),
        "external158 resumed binding/source",
    )
    check(
        record["model_sha256"] == binding["models"][cell["lane"]]["sha256"]
        and record["binary_sha256"] == sha(BIN),
        "external158 resumed actual model/binary",
    )
    validate_outcome(record)
    check(
        record["compute158"] == compute_summary(record),
        "external158 resumed compute accounting",
    )


def summarize(prepared):
    rows = []
    for cell in cells():
        path = completed_record(OUT / cell["student_label"] / (cell["id"] + ".json"))
        if path.exists():
            r = read(path)
            validate_resume(r, cell, *prepared[cell["student_label"]])
            rows.append(
                dict(
                    cell=cell,
                    status=r["status"],
                    native_wdl=r["native_wdl"],
                    native_process_started=r["native_process_started"],
                    native_move_count=r["native_move_count"],
                    external_move_count=r["external_move_count"],
                    external_search_count=r["external_search_count"],
                    zero_external_move_win=r["zero_external_move_win"],
                    zero_opponent_search_win=r["zero_opponent_search_win"],
                    win_after_opponent_search=r["win_after_opponent_search"],
                    compute158=r["compute158"],
                    path=str(path),
                    sha256=sha(path),
                    score_disagreement=r.get("score_disagreement", False),
                    nullalias=r["nullalias"],
                    paired_student_models=r["paired_student_models"],
                    whole_budget158=r.get("whole_budget158"),
                )
            )

    def counts(selected):
        wdl = collections.Counter(
            "U"
            if r["native_wdl"] is None
            else {-1: "L", 0: "D", 1: "W"}[r["native_wdl"]]
            for r in selected
        )
        return dict(
            N=len(selected),
            W=wdl["W"],
            D=wdl["D"],
            L=wdl["L"],
            unknown=wdl["U"],
            actual_native_process_starts=sum(
                r["native_process_started"] for r in selected
            ),
            statuses=dict(collections.Counter(r["status"] for r in selected)),
            compute_classes=dict(
                collections.Counter(r["compute158"]["classification"] for r in selected)
            ),
            zero_opponent_search_wins=sum(
                r["zero_opponent_search_win"] is True for r in selected
            ),
            zero_external_move_wins=sum(r["zero_external_move_win"] for r in selected),
            wins_after_opponent_search=sum(
                r["win_after_opponent_search"] is True for r in selected
            ),
        )

    result = dict(
        schema="origin158_external_summary/v1",
        planned=76,
        executed=len(rows),
        complete=len(rows) == 76,
        plan_sha256=sha(OUT / "PLAN158.json"),
        inputs_sha256=sha(OUT / "INPUTS158.json"),
        calibration_sha256=sha(OUT / "CALIBRATION158.json"),
        totals=counts(rows),
        by_student={
            label: counts([r for r in rows if r["cell"]["student_label"] == label])
            for label in LABELS
        },
        by_route={
            engine: counts([r for r in rows if r["cell"]["engine"] == engine])
            for engine in sorted({c["engine"] for c in cells()})
        },
        by_route_student={
            engine + "/" + label: counts(
                [
                    r
                    for r in rows
                    if r["cell"]["engine"] == engine
                    and r["cell"]["student_label"] == label
                ]
            )
            for engine in sorted({c["engine"] for c in cells()})
            for label in LABELS
        },
        blocked_lanes=prepared["F"][0]["blocked"],
        receipts=rows,
        claim="Finite selected openings and final48 F/J students; unknown outcomes stay unknown; no equal-compute or broad-strength assertion.",
    )
    write(OUT / "SUMMARY158.json", result)
    return result


def run():
    global ACTIVE_CELL, ACTIVE_BUDGET
    prepared = prepare()
    for label in LABELS:
        p = module(label)
        p.probe_specialists()
        seal_logs(ACTIVE)
    for ordinal, cell in enumerate(cells()):
        p = module(cell["student_label"])
        ACTIVE_CELL = cell
        plan, binding = prepared[cell["student_label"]]
        path = completed_record(ACTIVE / (cell["id"] + ".json"))
        if path.exists():
            validate_resume(read(path), cell, plan, binding)
        else:
            check(
                not list(ACTIVE.glob(cell["id"] + ".*.jsonl*")),
                "external158 unreceipted prefix retained; explicit recovery needed",
            )
            ACTIVE_BUDGET = WholeBudget(cell["whole_cpu_ns"], cell["wall_seconds"])
            try:
                result = p.run_one(cell)
            finally:
                ACTIVE_BUDGET = None
            actual_record = read(ACTIVE / (cell["id"] + ".json"))
            result.update(
                status=actual_record["status"], native_wdl=actual_record["native_wdl"]
            )
            log_receipts = seal_logs(ACTIVE)
            record_seal = seal(ACTIVE / (cell["id"] + ".json"))
            once(
                ACTIVE / (cell["id"] + ".compression.json"),
                dict(game=record_seal, logs=log_receipts),
            )
            print(
                "EXTERNAL158_GAME",
                cell["id"],
                result["status"],
                result["native_wdl"],
                flush=True,
            )
        NATIVES.pop(str(ACTIVE / (cell["id"] + ".native.jsonl")), None)
        ACTIVE_CELL = None
        if (ordinal + 1) % 8 == 0:
            summarize(prepared)
    locks_check(read(OUT / "INPUTS158.json")["locks"])
    result = summarize(prepared)
    print(
        "EXTERNAL158_COMPLETE", json.dumps(result["totals"], sort_keys=True), flush=True
    )
    return result


def selftest():
    global CALIBRATION
    check(task_delta({1: 3}, {1: 5, 2: 7}) == 9, "new thread runtime")
    check(task_delta({1: 3, 2: 5}, {1: 9}) is None, "exited thread must be unknown")
    check(task_delta({1: 3}, {1: 2}) is None, "negative CPU delta")
    check(task_delta(None, {1: 2}) is None, "missing CPU delta")
    cs = cells()
    check(
        len(routes()) == 19 and len({c["engine"] for c in cs}) == 8,
        "all route inventory",
    )
    check(
        {c["arm"] for c in cs} == {ARM}
        and {c["student_label"] for c in cs} == set(LABELS),
        "common F deployment",
    )
    check(
        all(
            sum(c["lane"] == lane and c["engine"] == engine for c in cs) == 4
            for lane, engine, _ in routes()
        ),
        "four cells per route-lane",
    )
    check(
        all(sum(c["student_label"] == label for c in cs) == 38 for label in LABELS),
        "balanced students",
    )
    check(
        read(
            ROOT
            / "docs/research/quartz_origin154_cpu_memory_20261205/MOHEX_REPAIR154.json"
        )["status"]
        == "IMPLEMENTATION_VERIFIED",
        "MoHex verified repair",
    )
    validate_outcome({"status": "CENSORED_WALL", "native_wdl": None})
    validate_outcome({"status": "CENSORED_CPU", "native_wdl": None})
    try:
        validate_outcome({"status": "CENSORED_WALL", "native_wdl": -1})
    except RuleError:
        pass
    else:
        raise RuleError("censored outcome was incorrectly scored")
    prior = CALIBRATION
    CALIBRATION = {"routes": {"chess|Stockfish": {"native_cpu_budget_ns": 100}}}
    fixture = {
        "cell": {"lane": "chess", "engine": "Stockfish"},
        "native_operations": [
            {"cmd": "search", "receipt": {"search": {"operation_process_cpu_ns": v}}}
            for v in (80, 120)
        ],
        "moves": [
            {"native_turn": False, "receipt": {"compute158": {"process_cpu_ns": 100}}}
            for _ in range(2)
        ],
        "external_decision_attempts": 2,
        "external_decision_count": 2,
        "unreceipted_native_request": None,
    }
    check(
        compute_summary(fixture)["classification"] == "MEASURED_IN_BAND",
        "equal measured means",
    )
    fixture["external_decision_attempts"] = 3
    check(
        compute_summary(fixture)["classification"] == "UNKNOWN",
        "unanswered external decision must remain unknown",
    )
    fixture["external_decision_attempts"] = 2
    fixture["moves"][0]["receipt"]["compute158"]["process_cpu_ns"] = None
    check(
        compute_summary(fixture)["classification"] == "UNKNOWN",
        "missing opponent CPU must remain unknown",
    )
    CALIBRATION = prior
    print(
        "EXTERNAL158_SELFTEST",
        json.dumps(
            dict(
                status="PASS",
                checks=14,
                routes=8,
                route_lane_pairs=19,
                starts=76,
                source_sha256=sha(__file__),
                inherited_helper_sha256=sha(HELPER),
                actual_games=0,
            ),
            sort_keys=True,
        ),
        flush=True,
    )


def clocktest():
    """Actual foreign-process clock check with workers born and joined inside."""
    source = """import json,sys,threading,time
print("READY",flush=True)
assert sys.stdin.readline().strip()=="GO"
start=time.process_time_ns()
def work():
    begin=time.thread_time_ns()
    while time.thread_time_ns()-begin<10_000_000:
        pass
workers=[threading.Thread(target=work) for _ in range(2)]
for worker in workers:worker.start()
for worker in workers:worker.join()
print(json.dumps({"process_cpu_ns":time.process_time_ns()-start}),flush=True)
assert sys.stdin.readline().strip()=="QUIT"
"""
    child = subprocess.Popen(
        [sys.executable, "-c", source],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def line():
        if not select.select([child.stdout], [], [], 10)[0]:
            raise TimeoutError("foreign clock test child timeout")
        value = child.stdout.readline()
        check(bool(value), "foreign clock test child EOF")
        return value.strip()

    try:
        check(line() == "READY", "foreign clock test handshake")
        tasks_before = task_cpu(child.pid)
        before, info = process_clock_ns(child.pid)
        check(before is not None, "foreign process clock unavailable")
        child.stdin.write("GO\n")
        child.stdin.flush()
        reported = json.loads(line())["process_cpu_ns"]
        after, after_info = process_clock_ns(child.pid)
        tasks_after = task_cpu(child.pid)
        check(
            after is not None and after >= before,
            "foreign process clock nonmonotonic/unavailable",
        )
        actual = after - before
        check(
            actual >= 0.99 * reported, "foreign process clock omitted ended worker CPU"
        )
        check(
            actual <= reported + 10_000_000, "foreign clock test unexplained CPU excess"
        )
        child.stdin.write("QUIT\n")
        child.stdin.flush()
        check(child.wait(timeout=10) == 0, "foreign clock test process exit")
        result = dict(
            schema="origin158_foreign_process_clock_test/v1",
            status="PASS",
            new_games=0,
            source_sha256=sha(__file__),
            created_utc=utc(),
            process_cpu_ns=actual,
            child_reported_process_cpu_ns=reported,
            schedstat_proxy_cpu_ns=task_delta(tasks_before, tasks_after),
            threads_before=tasks_before,
            threads_after=tasks_after,
            clock_before=info,
            clock_after=after_info,
            transient_workers=2,
            scope="Two CPU worker threads created and joined entirely between parent snapshots",
        )
        once(OUT / "PROCESS_CLOCK_TEST158.json", result)
        print("EXTERNAL158_CLOCKTEST", json.dumps(result, sort_keys=True), flush=True)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=("selftest", "clocktest", "prepare", "run", "summarize")
    )
    args = parser.parse_args()

    def execute():
        if args.command == "selftest":
            return selftest()
        if args.command == "clocktest":
            return clocktest()
        if args.command == "prepare":
            return prepare()
        if args.command == "run":
            return run()
        result = summarize(prepare())
        print(json.dumps(result["totals"], sort_keys=True), flush=True)
        return result

    invocation(
        execute, dict(external_command=args.command), RUN, driver.producer_identities()
    )


if __name__ == "__main__":
    main()
