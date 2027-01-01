#!/usr/bin/env python3
"""Fresh corrected-engine Origin158 experiment; every producer is source-bound."""

from pathlib import Path
import argparse
import base64
import collections
import concurrent.futures
import copy
import functools
import hashlib
import json
import math
import multiprocessing
import os
import random
import statistics
import sys
import time
import traceback

for _thread_environment in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_thread_environment] = "1"
import numpy as np

from engine_io158 import (
    BudgetExceeded,
    WholeBudget,
    append,
    canonical,
    completed_record,
    identity,
    invocation,
    read,
    seal,
    sha,
    utc,
    write,
)
from fit158 import array_identity, save_arrays, verify_arrays

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin158_variance_reuse_run_20261206"
DATA = Path("/home/cosmosapjw/quantum/research/quartz_current_data_20261205/data")
P157 = ROOT / "docs/research/quartz_origin157_teacher_cache_20261206"
RUN157 = ROOT.parent / "quartz_origin157_teacher_cache_run_20261206"
EXCLUSION = DATA.parent / "EXCLUSION157.json"
OLD_PANEL = RUN157 / "learning157/PANEL157.json"
OUT = RUN / "learning158"
PLAN = D / "ENGINE_PLAN158.json"
INPUTS = OUT / "INPUTS158.json"
CONTRACT = D / "ENGINE_CONTRACT158.json"
RELEASE = D / "RELEASE158.json"
BUDGET = RUN / "budget158/CALIBRATION158.json"
BINARY = RUN157 / "integration157/1796498687534812664/mcts_demo157"
BINARY_SHA = "9847d014a312a264a34ffe0aa5b070a48ed1cca755bfa12415f762a32e543066"
SEEDS = (1585101, 1585103, 1585107)
LABELS = ("F", "M", "J")
ARMS = {"F": "cpu_fresh156", "M": "cpu_memory156"}
COUNTS = {"train": 32, "calibration": 8, "test": 8, "play": 2}

sys.path.insert(0, str(ROOT / "docs/research/quartz_consolidation_20261205"))
import consolidation_runtime156 as relocation

R0 = relocation.load_context(ROOT, DATA, RUN / "inherited_context")
L = R0.L
# The inherited guard has already validated old provenance. These are the
# actual interpreter-local launch globals, not an unused wrapper constant.
if sha(BINARY) != BINARY_SHA:
    raise ValueError("corrected157 executable identity changed")
R0.BINARY = BINARY
L.BINARY = BINARY
L.Native.__init__.__defaults__ = (BINARY, None, 60)
family = R0.family
gap_tensors = R0.gap_tensors
loss_parts = R0.loss_parts
loss_parts_from_outputs = R0.loss_parts_from_outputs
measure = R0.measure
reference_proxy = R0.reference_proxy


def lanes():
    return R0.lanes()


def seed(*items):
    return L.stable_seed("origin158", *items)


def frozen_model(lane):
    return DATA / "frozen_models" / f"{lane}.bin"


def model(lane, sd, label):
    return OUT / "models" / lane / str(sd) / (label + ".bin")


def teacher_path(lane):
    return OUT / "teachers" / (lane + ".json.gz")


@functools.lru_cache(maxsize=1)
def panel():
    return read(OUT / "PANEL158.json")


def roots(lane, split):
    return panel()["lanes"][lane]["splits"][split]


@functools.lru_cache(maxsize=1)
def budgets():
    return read(BUDGET)


def cpu_budget(lane, nominal):
    return max(1000, round(budgets()["lanes"][lane]["nominal32_cpu_ns"] * nominal / 32))


class Native(R0.Native):
    def __init__(self, log, timeout=60):
        super().__init__(log, timeout)
        if Path(os.readlink(f"/proc/{self.p.pid}/exe")).resolve() != BINARY.resolve():
            self.close()
            raise ValueError("actual consumer launched a different binary")
        self._sealed158 = False

    def search(
        self, arm, model, iters=32, seed=158, deadline=None, resource="cpu", **kwargs
    ):
        if resource == "cpu":
            if kwargs.get("cpu_budget_ns") is None:
                kwargs["cpu_budget_ns"] = cpu_budget(self.state["lane"], iters)
            kwargs.setdefault("logical_limit", 4096)
        kwargs.setdefault("physical_cap", 4096)
        return super().search(
            arm, model, iters, seed, deadline, resource=resource, **kwargs
        )

    def close(self):
        result = super().close()
        if not getattr(self, "_sealed158", False):
            result["closed_protocol_log"] = seal(self.log)
            result["closed_stderr"] = seal(self.stderr_path)
            result["actual_binary"] = dict(path=str(BINARY), sha256=BINARY_SHA)
            self._sealed158 = True
        return result


def producer_identities():
    paths = [
        D / name
        for name in ("research158.py", "fit158.py", "engine_io158.py", "external158.py")
    ]
    paths += [
        Path(R0.__file__),
        Path(L.__file__),
        Path(relocation.__file__),
        CONTRACT,
        RELEASE,
    ]
    return {str(path): sha(path) for path in paths}


def require_release():
    release = read(RELEASE)
    if (
        not release
        or sha(CONTRACT)
        != "a9608d105261e45e7f655da2f9a5b4eb4595ac7dcf09ae0c4902fb23c69b2848"
    ):
        raise ValueError("R10 frozen engine contract/release missing or changed")
    return release


def exclusion_sets():
    value = read(EXCLUSION)
    if value["helper_sha256"] != sha(L.__file__):
        raise ValueError("inherited key helper identity changed")
    seen = {
        lane: {kind: set() for kind in ("full", "feature", "semantic")}
        for lane in lanes()
    }
    for reference in value["references"]:
        for kind, encoded in value["keysets"][reference["keyset"]].items():
            if encoded is not None:
                seen[reference["lane"]][kind].add(
                    base64.b64decode(encoded, validate=True)
                )
    previous = read(OLD_PANEL)
    for lane, entry in previous["lanes"].items():
        for records in entry["splits"].values():
            for root in records:
                for kind, key in L.key_bytes(root["state"]).items():
                    if key is not None:
                        seen[lane][kind].add(key)
    return seen


def validate_panel(value):
    if set(value["lanes"]) != set(lanes()):
        raise ValueError("fresh panel lane coverage changed")
    seen = exclusion_sets()
    for lane, entry in value["lanes"].items():
        for split, count in COUNTS.items():
            if len(entry["splits"][split]) != count:
                raise ValueError("fresh panel count changed")
            for root in entry["splits"][split]:
                if root["state"]["terminal"] or root["keys"] != L.root_keys(
                    root["state"]
                ):
                    raise ValueError("terminal or unbound fresh root")
                for kind, key in L.key_bytes(root["state"]).items():
                    if key is not None:
                        if key in seen[lane][kind]:
                            raise ValueError(
                                f"fresh panel alias {lane}/{split}/{kind}/{root['id']}"
                            )
                        seen[lane][kind].add(key)
    return True


def generate_panel():
    guard(require_inputs=False)
    destination = OUT / "PANEL158.json"
    if destination.exists():
        value = read(destination)
        validate_panel(value)
        return value
    old = exclusion_sets()
    entries = {}
    for lane in lanes():
        path = OUT / "panel_lanes" / (lane + ".json")
        if path.exists():
            entries[lane] = read(path)
            continue
        seen = old[lane]
        native = Native(OUT / "logs/panel" / (lane + ".jsonl"))
        entry = dict(lane=lane, splits={}, rejections=[])
        cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
        try:
            for split in ("play", "calibration", "test", "train"):
                chosen = []
                for ordinal in range(8192):
                    if len(chosen) == COUNTS[split]:
                        break
                    sd = seed("panel-v1", lane, split, ordinal)
                    rng = random.Random(sd)
                    state = native.open(lane, features=True)
                    depth = 2 + ordinal % 4
                    for _ in range(depth):
                        if state["terminal"]:
                            break
                        legal = sorted(
                            state["legal"],
                            key=lambda action: (
                                action["move_id"],
                                action["policy_idx"],
                            ),
                        )
                        state = native.step(
                            legal[rng.randrange(len(legal))]["move_id"], features=True
                        )
                    keys = L.key_bytes(state)
                    conflicts = [
                        kind
                        for kind, key in keys.items()
                        if key is not None and key in seen[kind]
                    ]
                    if state["terminal"] or conflicts:
                        entry["rejections"].append(
                            dict(
                                split=split,
                                ordinal=ordinal,
                                terminal=state["terminal"],
                                conflicts=conflicts,
                            )
                        )
                        continue
                    identifier = f"origin158:{lane}:{split}:{ordinal}"
                    chosen.append(
                        dict(
                            id=identifier + ":" + str(depth),
                            family_id=identifier,
                            split=split,
                            episode_ordinal=ordinal,
                            panel_seed=sd,
                            initial_options={},
                            history=state["history"],
                            keys=L.root_keys(state),
                            state=copy.deepcopy(state),
                        )
                    )
                    for kind, key in keys.items():
                        if key is not None:
                            seen[kind].add(key)
                if len(chosen) != COUNTS[split]:
                    raise ValueError(
                        f"fresh panel proposal shortfall {lane}/{split}/{len(chosen)}"
                    )
                entry["splits"][split] = chosen
            if any(op["request"]["cmd"] == "search" for op in native.operations):
                raise ValueError("panel selection performed search")
        except BaseException as error:
            write(
                OUT / "panel_failures" / (lane + ".json.gz"),
                dict(entry, error=repr(error)),
                immutable=True,
            )
            raise
        finally:
            life = native.close()
        if life["exit_code"] != 0:
            raise ValueError("fresh panel native process failed")
        entry.update(
            status="completed",
            evaluator_calls=0,
            native_process=life,
            allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - cpu0,
            wall_ns=time.perf_counter_ns() - wall0,
            binary_sha256=BINARY_SHA,
            exclusion_sha256=sha(EXCLUSION),
            previous157_panel_sha256=sha(OLD_PANEL),
        )
        write(path, entry, immutable=True)
        entries[lane] = entry
        print("PANEL158", lane, flush=True)
    value = dict(
        schema="origin158_fresh_panel/v1",
        lanes=entries,
        roots=1150,
        plan_sha256=sha(PLAN),
        binary_sha256=BINARY_SHA,
        contract_sha256=sha(CONTRACT),
        exclusion_sha256=sha(EXCLUSION),
        previous157_panel_sha256=sha(OLD_PANEL),
        sampling="seeded native-rule trajectories; exact-key exclusion, no independence claim",
    )
    validate_panel(value)
    write(destination, value, immutable=True)
    panel.cache_clear()
    return value


def calibrate():
    guard(require_inputs=False)
    if BUDGET.exists():
        value = read(BUDGET)
        if (
            value["panel_sha256"] != sha(OUT / "PANEL158.json")
            or value["binary_sha256"] != BINARY_SHA
        ):
            raise ValueError("CPU calibration input identity changed")
        return value
    rows = {}
    for lane in lanes():
        native = Native(RUN / "budget158/logs" / (lane + ".jsonl"))
        queries = []
        cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
        try:
            for root in roots(lane, "calibration")[:4]:
                native.open(
                    lane, root["history"], root["initial_options"], features=True
                )
                L.same_state(native.state, root["state"])
                result = native.search(
                    ARMS["F"],
                    frozen_model(lane),
                    32,
                    seed("calibration", lane, root["id"]),
                    resource="fixed_logical",
                )
                if result["iterations"] != 32:
                    raise ValueError(
                        "fixed32 calibration did not complete32 logical iterations"
                    )
                queries.append(dict(root_id=root["id"], search=result))
        finally:
            life = native.close()
        if life["exit_code"] != 0:
            raise ValueError("calibration native exit")
        rows[lane] = dict(
            nominal32_cpu_ns=max(
                1000,
                round(
                    statistics.median(
                        q["search"]["cpu_used_at_stop_ns"] for q in queries
                    )
                ),
            ),
            queries=queries,
            native_process=life,
            allin_cpu_ns=life["cpu_ns"] + time.process_time_ns() - cpu0,
            wall_ns=time.perf_counter_ns() - wall0,
        )
        print("BUDGET158", lane, rows[lane]["nominal32_cpu_ns"], flush=True)
    value = dict(
        schema="origin158_cpu_calibration/v1",
        binary_sha256=BINARY_SHA,
        plan_sha256=sha(PLAN),
        panel_sha256=sha(OUT / "PANEL158.json"),
        lanes=rows,
        rule="median four fresh32 stop CPU, scaled nominal/32; nominal values are not seconds",
    )
    write(BUDGET, value, immutable=True)
    budgets.cache_clear()
    return value


def prepare():
    require_release()
    value = dict(
        schema="origin158_engine_plan/v1",
        producer_identities=producer_identities(),
        contract_sha256=sha(CONTRACT),
        release_sha256=sha(RELEASE),
        exclusion_sha256=sha(EXCLUSION),
        previous157_panel_sha256=sha(OLD_PANEL),
        binary=identity(BINARY),
        integrated157_source_catalog=identity(P157 / "INTEGRATED_ENGINE157.json"),
        frozen_models={lane: identity(frozen_model(lane)) for lane in lanes()},
        lanes=lanes(),
        families=list(R0.FAMILIES),
        seeds=list(SEEDS),
        labels=list(LABELS),
        panel_protocol=read(CONTRACT)["panel"],
        calibration_protocol=read(CONTRACT)["calibration"],
        prospective_producer_freeze_before_panel=True,
    )
    write(PLAN, value, immutable=True)
    print("ENGINE_PLAN158_FROZEN", sha(PLAN), flush=True)
    return value


def freeze_inputs():
    guard(require_inputs=False)
    validate_panel(panel())
    if panel()["plan_sha256"] != sha(PLAN) or read(BUDGET)["plan_sha256"] != sha(PLAN):
        raise ValueError(
            "generated panel/calibration not bound to prospective producer"
        )
    value = dict(
        schema="origin158_generated_inputs/v1",
        plan_sha256=sha(PLAN),
        panel_sha256=sha(OUT / "PANEL158.json"),
        calibration_sha256=sha(BUDGET),
        exclusion_sha256=sha(EXCLUSION),
        previous157_panel_sha256=sha(OLD_PANEL),
        roots=1150,
        binary_sha256=BINARY_SHA,
    )
    write(INPUTS, value, immutable=True)
    print("ENGINE_INPUTS158_FROZEN", sha(INPUTS), flush=True)
    return value


def guard(require_inputs=True):
    value = read(PLAN)
    if value["producer_identities"] != producer_identities() or value[
        "binary"
    ] != identity(BINARY):
        raise ValueError("engine158 producer/binary changed after freeze")
    if value["frozen_models"] != {
        lane: identity(frozen_model(lane)) for lane in lanes()
    }:
        raise ValueError("common retained teacher model changed after freeze")
    if value["integrated157_source_catalog"] != identity(
        P157 / "INTEGRATED_ENGINE157.json"
    ):
        raise ValueError("corrected binary source catalog changed")
    for key, path in (
        ("exclusion_sha256", EXCLUSION),
        ("previous157_panel_sha256", OLD_PANEL),
    ):
        if value[key] != sha(path):
            raise ValueError("engine158 frozen input changed: " + key)
    if require_inputs:
        generated = read(INPUTS)
        if generated["plan_sha256"] != sha(PLAN):
            raise ValueError("generated engine inputs bound to another producer plan")
        for key, path in (
            ("panel_sha256", OUT / "PANEL158.json"),
            ("calibration_sha256", BUDGET),
        ):
            if generated[key] != sha(path):
                raise ValueError("generated engine input changed: " + key)
    return value


def normalized_tensors(rows, actions):
    """Alias aggregation/normalization in float64, one actual float32 cast."""
    torch = L.torch_runtime()
    xs, masks, policies, values, masses = [], [], [], [], []
    for row in rows:
        raw = np.asarray(row["policy"], dtype="<f8")
        legal = np.asarray(row["legal"], dtype=np.int64)
        if raw.shape != legal.shape or not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError("invalid raw typed target")
        if (legal < 0).any() or (legal >= actions).any():
            raise ValueError("raw target action outside model")
        classes = np.zeros(actions, dtype="<f8")
        np.add.at(classes, legal, raw)
        mask = np.zeros(actions, dtype=bool)
        mask[legal] = True
        mass = float(classes.sum(dtype=np.float64))
        if not mass > 0 or not mask.any():
            raise ValueError("empty normalized target")
        stored = (classes / mass).astype("<f4")
        value = np.float32(row["value"])
        if not np.isfinite(value) or abs(float(value)) > 1.00001:
            raise ValueError("invalid unchanged value target")
        xs.append(row["x"])
        masks.append(mask)
        policies.append(stored)
        values.append(value)
        masses.append(
            dict(
                raw_typed_mass=float(raw.sum(dtype=np.float64)),
                raw_class_mass=mass,
                stored_class_mass=float(stored.astype("<f8").sum()),
                typed_actions=len(legal),
                policy_classes=int(mask.sum()),
                value_raw=float(row["value"]),
                value_stored=float(value),
                value_rescaling=False,
            )
        )
    data = (
        torch.tensor(np.asarray(xs, dtype="<f4")),
        torch.tensor(np.asarray(masks)),
        torch.tensor(np.asarray(policies, dtype="<f4")),
        torch.tensor(np.asarray(values, dtype="<f4")),
    )
    return data, masses


def mixed_data(fresh, memory, alpha):
    torch = L.torch_runtime()
    if not torch.equal(fresh[0], memory[0]) or not torch.equal(fresh[1], memory[1]):
        raise ValueError("mixture inputs/masks differ")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("invalid mixture coefficient")
    if alpha == 0:
        return tuple(value.clone() for value in fresh)
    return (
        fresh[0].clone(),
        fresh[1].clone(),
        ((1 - alpha) * fresh[2].double() + alpha * memory[2].double()).float(),
        ((1 - alpha) * fresh[3].double() + alpha * memory[3].double()).float(),
    )


def initial_gradient(net, data):
    torch = L.torch_runtime()
    logits, prediction = net(data[0])
    logprob = torch.log_softmax(logits.masked_fill(~data[1], -1e9), 1)
    loss = (-(data[2] * logprob).sum(1) + (prediction - data[3]).square()).mean()
    gradients = torch.autograd.grad(loss, tuple(net.parameters()))
    if not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise ValueError("nonfinite actual initial full-network gradient")
    return np.concatenate([g.detach().numpy().reshape(-1) for g in gradients]).astype(
        "<f4"
    ), float(loss.detach())


def safe_alpha(geometry):
    caps = []
    for row in geometry:
        a, b = row["A"], row["b"]
        if a == 0:
            if b != 0:
                raise ValueError("zero direction has nonzero inner product")
            caps.append(1.0)
        else:
            caps.append(0.0 if b >= 0 else min(1.0, -2 * b / a))
    total_a = sum(row["A"] for row in geometry)
    vertex = -sum(row["b"] for row in geometry) / total_a if total_a > 0 else 0.0
    maximum = min(caps)
    return dict(
        alpha_vertex=vertex,
        alpha_mean_box=min(1.0, max(0.0, vertex)),
        alpha_max=maximum,
        alpha_nominal=min(maximum, max(0.0, vertex)),
        per_seed_caps=caps,
    )


def teacher_lane(lane):
    guard()
    destination = teacher_path(lane)
    if destination.exists():
        value = read(destination)
        if (
            value["plan_sha256"] != sha(PLAN)
            or value["inputs_sha256"] != sha(INPUTS)
            or len(value["queries"]) != 128
        ):
            raise ValueError("completed teacher binding/count changed")
        return dict(lane=lane, queries=128, reused=True)
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    queries, lifetimes = [], {}
    model_path = frozen_model(lane)
    try:
        for label in ("F", "M", "reference"):
            native = Native(OUT / "logs/teachers" / f"{lane}-{label}.jsonl")
            try:
                selected_splits = (
                    ("train", "calibration", "test")
                    if label == "reference"
                    else ("train", "calibration")
                )
                for split in selected_splits:
                    for root in roots(lane, split):
                        native.open(
                            lane,
                            root["history"],
                            root["initial_options"],
                            features=True,
                        )
                        L.same_state(native.state, root["state"])
                        if label == "reference":
                            result = native.search(
                                ARMS["F"],
                                model_path,
                                128,
                                seed("reference", lane, root["id"]),
                                resource="fixed_logical",
                                include_scores=True,
                            )
                            warmups = []
                        else:
                            warmups = [
                                native.search(
                                    ARMS[label],
                                    model_path,
                                    32,
                                    seed("teacher", lane, root["id"]),
                                )
                                for _ in range(2)
                            ]
                            result = native.search(
                                ARMS[label],
                                model_path,
                                32,
                                seed("teacher", lane, root["id"]),
                            )
                        row = dict(
                            root_id=root["id"],
                            split=split,
                            arm=label,
                            state_keys=root["keys"],
                            warmups=warmups,
                            search=result,
                            target=L.teacher_target(native.state, result),
                        )
                        if label == "reference":
                            row["proxy"] = reference_proxy(native.state, result)
                        queries.append(row)
            finally:
                lifetimes[label] = native.close()
            if lifetimes[label]["exit_code"] != 0:
                raise ValueError("teacher native exit failed")
        if len(queries) != 128:
            raise ValueError("teacher128 row contract changed")
        guard()
        result = dict(
            schema="origin158_teachers/v1",
            lane=lane,
            family=family(lane),
            plan_sha256=sha(PLAN),
            inputs_sha256=sha(INPUTS),
            teacher_model=L.model_identity(model_path),
            queries=queries,
            lifetimes=lifetimes,
            warmups_per_target=2,
            selected_horizon=3,
            warmup_cost_included=True,
            client_cpu_ns_before_save=time.process_time_ns() - cpu0,
            allin_cpu_ns_before_save=time.process_time_ns()
            - cpu0
            + sum(v["cpu_ns"] for v in lifetimes.values()),
            wall_ns_before_save=time.perf_counter_ns() - wall0,
        )
        write(destination, result, immutable=True)
    except BaseException as error:
        write(
            OUT / "teacher_failures" / (lane + ".json.gz"),
            dict(
                lane=lane,
                plan_sha256=sha(PLAN),
                queries=queries,
                lifetimes=lifetimes,
                error=repr(error),
                traceback=traceback.format_exc(),
            ),
            immutable=True,
        )
        raise
    print("TEACHER158", lane, len(queries), flush=True)
    return dict(lane=lane, queries=len(queries), artifact=identity(destination))


def write_model(path, net, actions):
    path = Path(path)
    raw = L.bytes_net(net, actions)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError("immutable158 model differs: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(raw)
    return L.model_identity(path)


def teacher_datasets(lane):
    teachers = read(teacher_path(lane))
    if teachers["plan_sha256"] != sha(PLAN) or teachers["inputs_sha256"] != sha(INPUTS):
        raise ValueError("teacher producer plan changed")
    actions = teachers["teacher_model"]["n_actions"]
    index = {(row["root_id"], row["arm"]): row for row in teachers["queries"]}
    datasets, normalization, proxies = {}, {}, {}
    for split in ("train", "calibration", "test"):
        ordered = roots(lane, split)
        proxies[split] = [index[root["id"], "reference"]["proxy"] for root in ordered]
        for label in ("F", "M", "reference") if split != "test" else ("reference",):
            key = label + "/" + split
            datasets[key], normalization[key] = normalized_tensors(
                [index[root["id"], label]["target"] for root in ordered], actions
            )
    return teachers, actions, datasets, normalization, proxies


def mixture_lane(lane):
    guard()
    directory = OUT / "mixtures" / lane
    path = directory / "mixture.json"
    if path.exists():
        value = read(path)
        if value["plan_sha256"] != sha(PLAN) or value["teacher_sha256"] != sha(
            teacher_path(lane)
        ):
            raise ValueError("mixture input provenance changed")
        for name in ("targets", "geometry_archive"):
            if sha(value[name]["path"]) != value[name]["sha256"]:
                raise ValueError("mixture original arrays changed")
            verify_arrays(value[name]["path"])
        return value
    directory.mkdir(parents=True, exist_ok=True)
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    torch = L.torch_runtime()
    teachers, actions, datasets, normalization, proxies = teacher_datasets(lane)
    fresh, memory, reference = (
        datasets[label + "/calibration"] for label in ("F", "M", "reference")
    )
    if not all(
        torch.equal(fresh[i], reference[i]) and torch.equal(memory[i], reference[i])
        for i in (0, 1)
    ):
        raise ValueError("calibration teachers do not share exact input/mask")
    nets, gradients, geometry, initials, feature_ids = {}, {}, [], {}, {}
    for sd in SEEDS:
        torch.manual_seed(sd)
        net = L.Net(actions)
        nets[sd] = net
        initials[str(sd)] = write_model(model(lane, sd, "init"), net, actions)
        for label, data in (("F", fresh), ("M", memory), ("reference", reference)):
            gradient, loss = initial_gradient(net, data)
            gradients[f"g_{sd}_{label}"] = gradient
        gf, gm, gr = (
            gradients[f"g_{sd}_{label}"].astype("<f8")
            for label in ("F", "M", "reference")
        )
        e, direction = gf - gr, gm - gf
        geometry.append(
            dict(
                seed=sd,
                A=float(np.dot(direction, direction)),
                b=float(np.dot(e, direction)),
                E_F=float(np.dot(e, e)),
                E_M=float(np.dot(gm - gr, gm - gr)),
                reference_gradient_norm2=float(np.dot(gr, gr)),
            )
        )
        with torch.no_grad():
            feature_ids[str(sd)] = array_identity(
                torch.relu(net.hidden(fresh[0])).numpy()
            )
    coefficients = safe_alpha(geometry)
    alpha = coefficients["alpha_nominal"]
    path_rows = []
    fallback = False
    final_mixed = None
    for attempt in range(9):
        mixed = mixed_data(fresh, memory, alpha)
        checks = []
        for row in geometry:
            sd = row["seed"]
            gj, observed_loss = initial_gradient(nets[sd], mixed)
            gradients[f"gJ_attempt{attempt}_{sd}"] = gj
            gf, gm, gr = (
                gradients[f"g_{sd}_{label}"].astype("<f8")
                for label in ("F", "M", "reference")
            )
            observed = gj.astype("<f8")
            error = float(np.dot(observed - gr, observed - gr))
            tolerance = (
                64
                * float(np.finfo(np.float32).eps)
                * max(1e-12, row["E_F"], row["E_M"], row["reference_gradient_norm2"])
            )
            affine_residual = observed - ((1 - alpha) * gf + alpha * gm)
            checks.append(
                dict(
                    seed=sd,
                    E_J=error,
                    E_F=row["E_F"],
                    tolerance=tolerance,
                    excess=error - row["E_F"],
                    accepted=error <= row["E_F"] + tolerance,
                    affine_gradient_residual_l2=float(np.linalg.norm(affine_residual)),
                    actual_mixed_initial_loss=observed_loss,
                )
            )
        path_rows.append(
            dict(
                attempt=attempt,
                alpha=alpha,
                terminal_exact_F_fallback=fallback,
                checks=checks,
                actual_stored_mass=mixed[2].double().sum(1).tolist(),
            )
        )
        if all(row["accepted"] for row in checks):
            final_mixed = mixed
            break
        if attempt < 8:
            alpha *= 0.5
    if final_mixed is None:
        alpha, fallback = 0.0, True
        final_mixed = mixed_data(fresh, memory, 0.0)
        if not all(
            a.numpy().tobytes() == b.numpy().tobytes()
            for a, b in zip(final_mixed, fresh)
        ):
            raise ValueError("terminal F fallback did not preserve exact target bytes")
        path_rows.append(
            dict(
                attempt="terminal_F_bytes",
                alpha=0.0,
                terminal_exact_F_fallback=True,
                new_joint_gradient_evaluations=0,
                checks=[
                    dict(
                        seed=row["seed"],
                        E_J=row["E_F"],
                        E_F=row["E_F"],
                        accepted=True,
                        authority="exact target bytes and already recorded actual gF",
                    )
                    for row in geometry
                ],
                actual_stored_mass=final_mixed[2].double().sum(1).tolist(),
            )
        )
    datasets["J/calibration"] = final_mixed
    datasets["J/train"] = mixed_data(datasets["F/train"], datasets["M/train"], alpha)
    arrays = {}
    for split in ("train", "calibration", "test"):
        reference_data = datasets["reference/" + split]
        arrays["x_" + split] = reference_data[0].numpy()
        arrays["mask_" + split] = reference_data[1].numpy()
        for label in (
            ("F", "M", "J", "reference") if split != "test" else ("reference",)
        ):
            data = datasets[label + "/" + split]
            if not torch.equal(data[0], reference_data[0]) or not torch.equal(
                data[1], reference_data[1]
            ):
                raise ValueError("stored158 dataset input/mask mismatch")
            arrays[f"policy_{label}_{split}"] = data[2].numpy()
            arrays[f"value_{label}_{split}"] = data[3].numpy()
    metadata = dict(
        schema="origin158_stored_targets/v1",
        lane=lane,
        plan_sha256=sha(PLAN),
        teacher_sha256=sha(teacher_path(lane)),
        alpha_actual=alpha,
        initial_models=initials,
        normalization_contract=read(CONTRACT)["target_normalization"],
        normalization=normalization,
        root_ids={
            split: [r["id"] for r in roots(lane, split)]
            for split in COUNTS
            if split != "play"
        },
    )
    targets = save_arrays(directory / "targets.npz", arrays, metadata)
    geom_archive = save_arrays(
        directory / "initial_gradients.npz",
        gradients,
        dict(
            schema="origin158_initial_gradient_geometry/v1",
            lane=lane,
            plan_sha256=sha(PLAN),
            initial_models=initials,
            calibration_feature_identities=feature_ids,
            actual_parameter_order=[
                name for name, _ in nets[SEEDS[0]].named_parameters()
            ],
            target_archive_sha256=targets["sha256"],
        ),
    )
    value = dict(
        schema="origin158_seed_safe_mixture/v1",
        lane=lane,
        family=family(lane),
        plan_sha256=sha(PLAN),
        teacher_sha256=sha(teacher_path(lane)),
        **coefficients,
        alpha_actual=alpha,
        terminal_exact_F_fallback=fallback,
        exact_F_target_alias=all(
            np.array_equal(arrays[f"policy_J_{split}"], arrays[f"policy_F_{split}"])
            and np.array_equal(arrays[f"value_J_{split}"], arrays[f"value_F_{split}"])
            for split in ("train", "calibration")
        ),
        geometry=geometry,
        actual_guard_path=path_rows,
        initial_models=initials,
        calibration_feature_identities=feature_ids,
        normalization=normalization,
        targets={k: v for k, v in targets.items() if k != "manifest"},
        geometry_archive={k: v for k, v in geom_archive.items() if k != "manifest"},
        used_training_or_test_outcomes=False,
        guard_status="finite_tolerance_implementation_control_not_real_arithmetic_certificate",
        selector_cpu_ns_before_receipt=time.process_time_ns() - cpu0,
        selector_wall_ns_before_receipt=time.perf_counter_ns() - wall0,
    )
    write(path, value, immutable=True)
    print(
        "MIXTURE158", lane, alpha, "F_ALIAS", value["exact_F_target_alias"], flush=True
    )
    return value


def freeze_mixtures():
    rows = [mixture_lane(lane) for lane in lanes()]
    value = dict(
        schema="origin158_mixture_summary/v1",
        plan_sha256=sha(PLAN),
        expected=23,
        completed=len(rows),
        records=[
            dict(
                row, artifact=identity(OUT / "mixtures" / row["lane"] / "mixture.json")
            )
            for row in rows
        ],
        frozen_before_any_training_or_test_metric=True,
    )
    write(OUT / "MIXTURE_SUMMARY158.json", value, immutable=True)
    return value


def require_mixture_freeze():
    value = read(OUT / "MIXTURE_SUMMARY158.json")
    if value["plan_sha256"] != sha(PLAN) or value["completed"] != 23:
        raise ValueError("all23 J coefficients must freeze before training/test use")
    for row in value["records"]:
        if sha(row["artifact"]["path"]) != row["artifact"]["sha256"]:
            raise ValueError("frozen lane mixture changed")
    return value


def stored_dataset(lane, label, split):
    torch = L.torch_runtime()
    mixture = read(OUT / "mixtures" / lane / "mixture.json")
    if sha(mixture["targets"]["path"]) != mixture["targets"]["sha256"]:
        raise ValueError("stored target archive changed")
    with np.load(mixture["targets"]["path"], allow_pickle=False) as archive:
        return tuple(
            torch.tensor(archive[name].copy())
            for name in (
                "x_" + split,
                "mask_" + split,
                f"policy_{label}_{split}",
                f"value_{label}_{split}",
            )
        )


def export_head_inputs(lane):
    guard()
    require_mixture_freeze()
    torch = L.torch_runtime()
    records = []
    mixture_path = OUT / "mixtures" / lane / "mixture.json"
    mixture = read(mixture_path)
    for sd in SEEDS:
        cpu0 = time.process_time_ns()
        directory = OUT / "head_inputs" / lane / str(sd)
        meta_path = directory / "meta.json"
        if meta_path.exists():
            record = read(meta_path)
            if sha(record["npz"]["path"]) != record["npz"]["sha256"]:
                raise ValueError("head export changed")
            verify_arrays(record["npz"]["path"])
            records.append(record)
            continue
        net = L.load_net(model(lane, sd, "init"))
        arrays = {}
        for split in ("train", "calibration", "test"):
            data = stored_dataset(lane, "J" if split == "train" else "reference", split)
            with torch.no_grad():
                hidden = torch.relu(net.hidden(data[0])).numpy().astype("<f8")
            arrays["H_" + split] = np.concatenate(
                (hidden, np.ones((len(hidden), 1), dtype="<f8")), axis=1
            )
            arrays["Q_" + split] = data[2].numpy().astype("<f8")
            arrays["mask_" + split] = data[1].numpy()
            arrays["mass_" + split] = arrays["Q_" + split].sum(axis=1, dtype=np.float64)
        arrays["W0"] = np.concatenate(
            (
                net.policy.weight.detach().numpy().astype("<f8"),
                net.policy.bias.detach().numpy().astype("<f8")[:, None],
            ),
            axis=1,
        )
        metadata = dict(
            schema="origin158_frozen_head_input/v1",
            lane=lane,
            family=family(lane),
            seed=sd,
            initial_model=identity(model(lane, sd, "init")),
            engine_plan=identity(PLAN),
            engine_inputs=identity(INPUTS),
            mixture=identity(mixture_path),
            teacher=identity(teacher_path(lane)),
            panel=identity(OUT / "PANEL158.json"),
            binary=identity(BINARY),
            sources=producer_identities(),
            root_ids={
                split: [r["id"] for r in roots(lane, split)]
                for split in ("train", "calibration", "test")
            },
            feature_contract="actual initial float32 ReLU features cast tofloat64 plus unit bias; frozen thereafter",
            objective_contract="separate fixed-feature float64 policy-head CE; no value MSE in exported objective",
            target_contract="Jtrain, namedfresh128 reference calibration/test, exact storedfloat32targets casttof64",
        )
        archive = save_arrays(directory / "input.npz", arrays, metadata)
        record = dict(
            metadata,
            npz={k: v for k, v in archive.items() if k != "manifest"},
            arrays=archive["manifest"]["arrays"],
            export_cpu_ns_before_receipt=time.process_time_ns() - cpu0,
        )
        write(meta_path, record, immutable=True)
        records.append(record)
    print("HEAD_EXPORT158", lane, len(records), flush=True)
    return records


def fit_lane(lane):
    from fit158 import actual_fit

    guard()
    require_mixture_freeze()
    torch = L.torch_runtime()
    destination = OUT / "fits" / (lane + ".json")
    if destination.exists():
        value = read(destination)
        for fit in value["fits"]:
            validate_fit(fit)
        return dict(lane=lane, fits=len(value["fits"]), reused=True)
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    teachers, actions, unused, normalization, proxies = teacher_datasets(lane)
    del unused
    gaps = gap_tensors(proxies["train"], actions)
    data = {label: stored_dataset(lane, label, "train") for label in LABELS}
    held = {
        split: (
            stored_dataset(lane, "reference", split),
            gap_tensors(proxies[split], actions),
        )
        for split in ("calibration", "test")
    }
    native = Native(OUT / "logs/inference" / (lane + ".jsonl"))
    receipts = []
    try:
        for sd in SEEDS:
            initial_path = model(lane, sd, "init")
            initial = L.load_net(initial_path, actions)
            initial_metrics = {
                split: measure(initial, *arguments) for split, arguments in held.items()
            }
            offset = (lanes().index(lane) + SEEDS.index(sd)) % 3
            order = list(LABELS[offset:] + LABELS[:offset])
            for label in order:
                path = model(lane, sd, label)
                receipt_path = path.with_suffix(".fit.json")
                if receipt_path.exists():
                    fit = read(receipt_path)
                    validate_fit(fit)
                    receipts.append(fit)
                    continue
                net = copy.deepcopy(initial)
                training = actual_fit(
                    net,
                    data[label],
                    gaps,
                    label,
                    OUT / "gradients" / lane / str(sd) / label,
                    api=sys.modules[__name__],
                )
                ident = write_model(path, net, actions)
                if training["changed_parameters"] <= 0 or ident["sha256"] == sha(
                    initial_path
                ):
                    raise ValueError("full-network fit did not update actual model")
                root = roots(lane, "calibration")[0]
                native.open(
                    lane, root["history"], root["initial_options"], features=True
                )
                response = native.search(
                    ARMS["F"],
                    path,
                    1,
                    seed("inference", lane, sd, label),
                    resource="fixed_logical",
                )
                inference = L.check_inference(net, native.state, response)
                fit = dict(
                    training,
                    schema="origin158_fit/v1",
                    status="completed",
                    lane=lane,
                    family=family(lane),
                    seed=sd,
                    arm=label,
                    teacher=label,
                    plan_sha256=sha(PLAN),
                    teacher_sha256=sha(teacher_path(lane)),
                    inputs_sha256=sha(INPUTS),
                    mixture_sha256=sha(OUT / "mixtures" / lane / "mixture.json"),
                    target_archive_sha256=sha(OUT / "mixtures" / lane / "targets.npz"),
                    initial_sha256=sha(initial_path),
                    final_sha256=ident["sha256"],
                    model_path=str(path),
                    fit_order=order,
                    inference=inference,
                    heldout_reference={
                        split: measure(net, *arguments)
                        for split, arguments in held.items()
                    },
                    initial_heldout_reference=initial_metrics,
                )
                write(receipt_path, fit, immutable=True)
                receipts.append(fit)
    finally:
        life = native.close()
        append(
            OUT / "fit_calls" / (lane + ".jsonl"),
            dict(
                plan_sha256=sha(PLAN),
                completed_receipts=len(receipts),
                native_process=life,
                client_cpu_ns=time.process_time_ns() - cpu0,
                wall_ns=time.perf_counter_ns() - wall0,
            ),
        )
    if life["exit_code"] != 0 or len(receipts) != 9:
        raise ValueError(
            "lane did not complete nine actual fits and clean inference process"
        )
    aliases = [
        dict(
            seed=sd,
            comparison=label + "/F",
            equal=sha(model(lane, sd, label)) == sha(model(lane, sd, "F")),
            candidate_sha256=sha(model(lane, sd, label)),
            baseline_sha256=sha(model(lane, sd, "F")),
        )
        for sd in SEEDS
        for label in ("M", "J")
    ]
    value = dict(
        schema="origin158_lane_fits/v1",
        lane=lane,
        plan_sha256=sha(PLAN),
        fits=receipts,
        aliases=aliases,
        native_process=life,
        allin_cpu_ns_before_save=time.process_time_ns() - cpu0 + life["cpu_ns"],
        allin_wall_ns_before_save=time.perf_counter_ns() - wall0,
        cost_scope="lane training+native inference; acquisition/selector/export separate; outer invocation includes serialization",
    )
    write(destination, value, immutable=True)
    print("FIT158", lane, len(receipts), flush=True)
    return dict(lane=lane, fits=len(receipts))


def validate_fit(fit):
    if (
        fit["schema"] != "origin158_fit/v1"
        or fit["status"] != "completed"
        or fit["updates"] != 48
        or fit["plan_sha256"] != sha(PLAN)
        or fit["final_sha256"] != sha(fit["model_path"])
        or fit["inputs_sha256"] != sha(INPUTS)
        or fit["initial_sha256"] != sha(model(fit["lane"], fit["seed"], "init"))
        or fit["teacher_sha256"] != sha(teacher_path(fit["lane"]))
        or fit["mixture_sha256"] != sha(OUT / "mixtures" / fit["lane"] / "mixture.json")
    ):
        raise ValueError("actual fit/model/source identity changed")
    archive = fit["gradient_archive"]
    if sha(archive["path"]) != archive["sha256"]:
        raise ValueError("actual gradient archive changed")


def fit_summary():
    records, aliases = [], []
    for lane in lanes():
        path = OUT / "fits" / (lane + ".json")
        if not path.exists():
            continue
        summary = read(path)
        aliases.extend(
            dict(lane=lane, family=family(lane), **row) for row in summary["aliases"]
        )
        for fit in summary["fits"]:
            validate_fit(fit)
            records.append(
                dict(
                    lane=lane,
                    family=family(lane),
                    seed=fit["seed"],
                    label=fit["arm"],
                    model_sha256=fit["final_sha256"],
                    initial_model_sha256=fit["initial_sha256"],
                    fit_receipt=identity(
                        Path(fit["model_path"]).with_suffix(".fit.json")
                    ),
                    gradient_archive=fit["gradient_archive"],
                    heldout_reference=fit["heldout_reference"],
                    initial_heldout_reference=fit["initial_heldout_reference"],
                    fit_only_cpu_ns=fit["train_cpu_ns"],
                    fit_only_wall_ns=fit["train_wall_ns"],
                    source_identities=fit["source_identities"],
                    teacher_sha256=fit["teacher_sha256"],
                    mixture_sha256=fit["mixture_sha256"],
                    target_archive_sha256=fit["target_archive_sha256"],
                )
            )
    pairs = []
    index = {(row["lane"], row["seed"], row["label"]): row for row in records}
    for lane in lanes():
        for sd in SEEDS:
            if (lane, sd, "F") not in index:
                continue
            baseline = index[lane, sd, "F"]
            for label in ("M", "J"):
                if (lane, sd, label) not in index:
                    continue
                candidate = index[lane, sd, label]
                denominator = baseline["heldout_reference"]["test"]["loss"]
                pairs.append(
                    dict(
                        lane=lane,
                        family=family(lane),
                        seed=sd,
                        comparison=label + "/F",
                        baseline_component=baseline["fit_receipt"],
                        candidate_component=candidate["fit_receipt"],
                        baseline_model_sha256=baseline["model_sha256"],
                        candidate_model_sha256=candidate["model_sha256"],
                        baseline_test_loss=denominator,
                        candidate_test_loss=candidate["heldout_reference"]["test"][
                            "loss"
                        ],
                        relative_test_loss_reduction=(
                            denominator - candidate["heldout_reference"]["test"]["loss"]
                        )
                        / denominator,
                        unit="dimensionless_relative_test_loss_reduction",
                        nullalias=baseline["model_sha256"] == candidate["model_sha256"],
                    )
                )
    value = dict(
        schema="origin158_fit_summary/v1",
        plan_sha256=sha(PLAN),
        expected=207,
        completed=len(records),
        records=records,
        aliases=aliases,
        comparisons=pairs,
        aggregation="mean seeds withinlane, equal lanes withinfamily, equal sixfamilies",
        cost_boundary="fit_only fields nested; shared acquisition/selector/export costs in outer invocation receipts",
    )
    write(OUT / "FIT_SUMMARY158.json", value)
    return value


def ply_cap(lane):
    if family(lane) == "go":
        n = int(lane[2:].split("_")[0])
        return 3 * n * n + 64
    return {
        "tictactoe": 9,
        "gravity_connect4": 42,
        "hex5": 25,
        "chess": 240,
        "chess960": 240,
    }.get(lane, 225)


def game_specs():
    rows = []
    for lane in lanes():
        for contrast in ("search", "transfer"):
            for sd in SEEDS:
                for ordinal, root in enumerate(roots(lane, "play")):
                    for side in (1, -1):
                        rows.append(
                            dict(
                                id=f"{contrast}-{lane}-{sd}-{side}-o{ordinal}",
                                lane=lane,
                                family=family(lane),
                                contrast=contrast,
                                seed=sd,
                                candidate_player=side,
                                opening_index=ordinal,
                                opening=root,
                                max_plies=ply_cap(lane),
                                whole_cpu_ns=10_000_000_000,
                                wall_seconds=60,
                            )
                        )
    if len(rows) != 552:
        raise ValueError("native game552 schedule changed")
    return rows


def game_one(spec):
    budget = WholeBudget(spec["whole_cpu_ns"], spec["wall_seconds"])
    guard()
    destination = OUT / "games" / (spec["id"] + ".json.gz")
    if destination.exists():
        record = read(destination)
        if record["spec"] != spec or record["plan_sha256"] != sha(PLAN):
            raise ValueError("completed native game identity changed")
        return dict(id=spec["id"], reused=True, status=record["status"])
    lane, sd, side = spec["lane"], spec["seed"], spec["candidate_player"]
    models = {
        side: model(lane, sd, "J" if spec["contrast"] == "transfer" else "F"),
        -side: model(lane, sd, "F"),
    }
    arms = {
        side: ARMS["M"] if spec["contrast"] == "search" else ARMS["F"],
        -side: ARMS["F"],
    }
    model_ids = {str(player): L.model_identity(path) for player, path in models.items()}
    alias = model_ids["1"]["sha256"] == model_ids["-1"]["sha256"]
    nullalias = spec["contrast"] == "transfer" and alias
    if spec["contrast"] == "search" and not alias:
        raise ValueError("same-evaluator search comparison lost model identity")
    for path in models.values():
        validate_fit(read(path.with_suffix(".fit.json")))
    players, lifetimes, state = {}, {}, None
    record = dict(
        schema="origin158_native_game/v1",
        id=spec["id"],
        spec=spec,
        lane=lane,
        family=family(lane),
        contrast=spec["contrast"],
        plan_sha256=sha(PLAN),
        inputs_sha256=sha(INPUTS),
        model_identities=model_ids,
        same_model_bytes=alias,
        nullalias=nullalias,
        strength_credit_eligible=not nullalias,
        alias_classification="contrast_transfer_byte_alias_null"
        if nullalias
        else "contrast_search_same_evaluator"
        if spec["contrast"] == "search"
        else "distinct_transfer_models",
        moves=[],
        overlap_encounters=[],
        status="running",
        candidate_outcome=None,
        player_arms={str(k): v for k, v in arms.items()},
    )
    keysets = {
        split: {
            kind: {
                r["keys"][kind]
                for r in roots(lane, split)
                if r["keys"][kind] is not None
            }
            for kind in ("full", "feature", "semantic")
        }
        for split in ("train", "calibration", "test")
    }
    stop = "ply_limit"
    try:
        root = spec["opening"]
        for player in (1, -1):
            native = Native(OUT / "logs/games" / f"{spec['id']}-p{player}.jsonl")
            players[player] = native
            budget.watch(native.p)
            state = native.open(
                lane,
                root["history"],
                root["initial_options"],
                features=True,
                deadline=budget.deadline,
            )
            L.same_state(state, root["state"])
        for ply in range(spec["max_plies"]):
            if state["terminal"]:
                break
            before_cost = budget.check()
            keys = L.root_keys(state)
            matches = {
                split: [
                    kind
                    for kind, value in keys.items()
                    if value is not None and value in tab[kind]
                ]
                for split, tab in keysets.items()
            }
            if any(matches.values()):
                record["overlap_encounters"].append(
                    dict(ply=ply, keys=keys, matches=matches)
                )
            player = state["current_player"]
            native = players[player]
            result = native.search(
                arms[player],
                models[player],
                16,
                seed(
                    "game",
                    spec["contrast"],
                    lane,
                    sd,
                    spec["opening_index"],
                    ply,
                    player,
                ),
                budget.deadline,
            )
            chosen = result["chosen"]
            if (chosen["move_id"], chosen["policy_idx"]) not in {
                (a["move_id"], a["policy_idx"]) for a in state["legal"]
            }:
                raise ValueError("native chosen typed action illegal")
            record["moves"].append(
                dict(
                    ply=ply,
                    player=player,
                    arm=arms[player],
                    history=state["history"],
                    state_keys=keys,
                    search=result,
                    before_decision_budget=before_cost,
                    after_decision_budget=budget.snapshot(),
                )
            )
            advanced = [
                n.step(chosen["move_id"], features=True, deadline=budget.deadline)
                for n in players.values()
            ]
            L.same_state(advanced[0], advanced[1])
            state = advanced[0]
        record.update(L.outcome_record(state, side, stop))
    except BudgetExceeded as error:
        record.update(
            status="censored",
            terminal=False,
            candidate_outcome=None,
            outcome_first=None,
            stop_reason=error.reason,
            budget_stop=error.snapshot,
        )
    except TimeoutError as error:
        record.update(
            status="censored",
            terminal=False,
            candidate_outcome=None,
            outcome_first=None,
            stop_reason="wall_limit",
            error=str(error),
        )
    except BaseException as error:
        record.update(
            status="error",
            candidate_outcome=None,
            stop_reason="execution_error",
            error=repr(error),
            traceback=traceback.format_exc(),
        )
    finally:
        for player, native in players.items():
            lifetimes[str(player)] = native.close()
    bad = next((v["exit_code"] for v in lifetimes.values() if v["exit_code"] != 0), 0)
    record.update(
        native_process=dict(
            processes=lifetimes,
            exit_code=bad,
            cpu_ns=sum(v["cpu_ns"] for v in lifetimes.values()),
        ),
        last_state=state,
        final_budget=budget.snapshot(),
        per_player_answered_evaluations=[
            L.count_answered_evaluations(n.operations, n.pending)
            for n in players.values()
        ],
    )
    L.invalidate_failed_exit(record, bad)
    record["allin_cpu_ns_before_save"] = record["final_budget"]["whole_cpu_ns"]
    write(destination, record, immutable=True)
    print(
        "GAME158", spec["id"], record["status"], record["candidate_outcome"], flush=True
    )
    return dict(id=spec["id"], status=record["status"])


def game_summary():
    rows = []
    for spec in game_specs():
        path = OUT / "games" / (spec["id"] + ".json.gz")
        if not path.exists():
            continue
        record = read(path)
        if record["spec"] != spec or record["plan_sha256"] != sha(PLAN):
            raise ValueError("native summary record binding changed")
        rows.append(
            dict(
                id=spec["id"],
                lane=spec["lane"],
                family=family(spec["lane"]),
                contrast=spec["contrast"],
                seed=spec["seed"],
                opening_index=spec["opening_index"],
                candidate_player=spec["candidate_player"],
                status=record["status"],
                stop_reason=record["stop_reason"],
                candidate_outcome=record["candidate_outcome"],
                nullalias=record["nullalias"],
                strength_credit_eligible=record["strength_credit_eligible"],
                model_identities=record["model_identities"],
                artifact=identity(path),
                allin_cpu_ns_before_save=record["allin_cpu_ns_before_save"],
                final_budget=record["final_budget"],
            )
        )
    value = dict(
        schema="origin158_native_game_summary/v1",
        plan_sha256=sha(PLAN),
        expected=552,
        completed=len(rows),
        records=rows,
        claim="finite selected openings; null aliases and unknown endpoints are not strength improvements",
    )
    write(OUT / "GAME_SUMMARY158.json", value)
    return value


def root_diagnostic_lane(lane):
    guard()
    require_mixture_freeze()
    destination = OUT / "root_diagnostics" / (lane + ".json.gz")
    if destination.exists():
        value = read(destination)
        if value["plan_sha256"] != sha(PLAN) or len(value["records"]) != 72:
            raise ValueError("completed root diagnostic changed")
        return dict(lane=lane, records=72, reused=True)
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    references, records, lifetimes = [], [], {}
    native = Native(OUT / "logs/root_diagnostics" / (lane + "-reference.jsonl"))
    try:
        for root in roots(lane, "test"):
            native.open(lane, root["history"], root["initial_options"], features=True)
            L.same_state(native.state, root["state"])
            result = native.search(
                ARMS["F"],
                frozen_model(lane),
                512,
                seed("high-reference", lane, root["id"]),
                resource="fixed_logical",
                include_scores=True,
            )
            references.append(
                dict(
                    root_id=root["id"],
                    search=result,
                    proxy=reference_proxy(native.state, result),
                    model=L.model_identity(frozen_model(lane)),
                )
            )
    finally:
        lifetimes["reference"] = native.close()
    reference_map = {row["root_id"]: row for row in references}
    for sd in SEEDS:
        for label, student, arm in (
            ("F_model/fresh", "F", ARMS["F"]),
            ("F_model/memory", "F", ARMS["M"]),
            ("J_model/fresh", "J", ARMS["F"]),
        ):
            path = model(lane, sd, student)
            validate_fit(read(path.with_suffix(".fit.json")))
            native = Native(
                OUT
                / "logs/root_diagnostics"
                / f"{lane}-{sd}-{label.replace('/', '_')}.jsonl"
            )
            try:
                for root in roots(lane, "test"):
                    native.open(
                        lane, root["history"], root["initial_options"], features=True
                    )
                    L.same_state(native.state, root["state"])
                    answers = []
                    proxy = reference_map[root["id"]]["proxy"]
                    typed = {
                        (row["move_id"], row["policy_idx"]): row
                        for row in proxy["typed"]
                    }
                    for horizon in range(1, 4):
                        result = native.search(
                            arm, path, 16, seed("root-diagnostic", lane, sd, root["id"])
                        )
                        action = result["chosen"]
                        chosen = typed[action["move_id"], action["policy_idx"]]
                        answers.append(
                            dict(
                                horizon=horizon,
                                search=result,
                                proxy_regret=proxy["qstar"] - chosen["qhat"],
                                chosen_reference_imputed=chosen["imputed"],
                                unit="dimensionless_named512_reference_proxy_regret",
                            )
                        )
                    records.append(
                        dict(
                            lane=lane,
                            family=family(lane),
                            seed=sd,
                            consumer=label,
                            root_id=root["id"],
                            model=L.model_identity(path),
                            fit_receipt=identity(path.with_suffix(".fit.json")),
                            answers=answers,
                            primary_horizon=3,
                            paid_horizons=3,
                            primary_proxy_regret=answers[2]["proxy_regret"],
                            horizon1_proxy_regret=answers[0]["proxy_regret"],
                            total_evaluator_calls=sum(
                                row["search"]["evaluator_calls"] for row in answers
                            ),
                            total_search_operation_cpu_ns=sum(
                                row["search"]["operation_process_cpu_ns"]
                                for row in answers
                            ),
                            reference_visited_fraction=proxy["visited_fraction"],
                            alias_floor=proxy["alias_floor"],
                        )
                    )
            finally:
                lifetimes[f"{sd}/{label}"] = native.close()
    if any(row["exit_code"] != 0 for row in lifetimes.values()) or len(records) != 72:
        raise ValueError("root diagnostic count or process exit violated")
    value = dict(
        schema="origin158_root_diagnostic/v1",
        lane=lane,
        family=family(lane),
        plan_sha256=sha(PLAN),
        inputs_sha256=sha(INPUTS),
        references=references,
        records=records,
        lifetimes=lifetimes,
        reference_queries=8,
        consumer_queries=216,
        all_warmup_reference_cost_charged=True,
        client_cpu_ns_before_save=time.process_time_ns() - cpu0,
        allin_cpu_ns_before_save=time.process_time_ns()
        - cpu0
        + sum(row["cpu_ns"] for row in lifetimes.values()),
        wall_ns_before_save=time.perf_counter_ns() - wall0,
        claim="named finite-search reference proxy; no true-score error bound, no terminal-strength inference",
    )
    write(destination, value, immutable=True)
    print("ROOT_DIAGNOSTIC158", lane, len(records), flush=True)
    return dict(lane=lane, records=len(records))


def root_summary():
    records, references, artifacts = [], [], []
    for lane in lanes():
        path = OUT / "root_diagnostics" / (lane + ".json.gz")
        if not path.exists():
            continue
        value = read(path)
        if value["plan_sha256"] != sha(PLAN):
            raise ValueError("root diagnostic summary provenance mismatch")
        artifact = identity(path)
        artifacts.append(artifact)
        for row in value["references"]:
            proxy = {
                key: val
                for key, val in row["proxy"].items()
                if key not in ("typed", "class_min")
            }
            references.append(
                dict(
                    lane=lane,
                    family=family(lane),
                    root_id=row["root_id"],
                    model=row["model"],
                    proxy=proxy,
                    artifact=artifact,
                )
            )
        for row in value["records"]:
            compact = {key: val for key, val in row.items() if key != "answers"}
            compact["answers"] = [
                dict(
                    horizon=answer["horizon"],
                    chosen=answer["search"]["chosen"],
                    proxy_regret=answer["proxy_regret"],
                    chosen_reference_imputed=answer["chosen_reference_imputed"],
                    evaluator_calls=answer["search"]["evaluator_calls"],
                    operation_process_cpu_ns=answer["search"][
                        "operation_process_cpu_ns"
                    ],
                    unit=answer["unit"],
                )
                for answer in row["answers"]
            ]
            records.append(dict(compact, artifact=artifact))
    value = dict(
        schema="origin158_root_summary/v1",
        plan_sha256=sha(PLAN),
        expected_reference_roots=184,
        expected_consumer_records=1656,
        completed_reference_roots=len(references),
        completed_consumer_records=len(records),
        records=records,
        references=references,
        artifacts=artifacts,
        primary_horizon=3,
        all3_horizons_paid=True,
        true_score_error_bound=None,
        unit="dimensionless_named512_reference_proxy_regret",
    )
    write(OUT / "ROOT_SUMMARY158.json", value)
    return value


def analysis_inputs():
    files = {
        "fits": OUT / "FIT_SUMMARY158.json",
        "mixtures": OUT / "MIXTURE_SUMMARY158.json",
        "roots": OUT / "ROOT_SUMMARY158.json",
        "native_games": OUT / "GAME_SUMMARY158.json",
        "external": RUN / "external158/SUMMARY158.json",
    }
    value = dict(
        schema="origin158_engine_analysis_inputs/v1",
        engine_plan=identity(PLAN),
        engine_inputs=identity(INPUTS),
        engine_contract=identity(CONTRACT),
        binary=identity(BINARY),
        sources=producer_identities(),
        summaries={
            name: identity(path) for name, path in files.items() if path.exists()
        },
        invocation_receipts=[
            identity(path) for path in sorted((RUN / "invocations158").glob("*.json"))
        ],
        missing_summaries=[name for name, path in files.items() if not path.exists()],
        no_old157_training_losses_recredited=True,
    )
    write(D / "ENGINE_ANALYSIS_INPUTS158.json", value)
    return value


def controls():
    """New seams only: no fresh scientific panel, fit or game."""
    require_release()
    directory = RUN / "engine_controls158"
    if (directory / "CONTROLS158.json").exists():
        raise FileExistsError("implementation control already retained")
    directory.mkdir(parents=True, exist_ok=True)
    torch = L.torch_runtime()
    # Duplicate typed aliases have a defined class target and no float32
    # incremental summation dependency.
    fixture = dict(
        x=[0.0] * 256, legal=[0, 0, 2], policy=[0.2, 0.3, 0.50000001], value=0.125
    )
    data, mass = normalized_tensors([fixture], 3)
    expected = np.array([0.5 / 1.00000001, 0, 0.50000001 / 1.00000001], dtype="<f4")
    assert np.array_equal(data[2].numpy()[0], expected) and data[1].tolist() == [
        [True, False, True]
    ]
    torch.manual_seed(1580001)
    net = L.Net(3)
    memory = tuple(value.clone() for value in data)
    memory[2][0] = torch.tensor([0.8, 0, 0.2])
    memory[3][0] = -0.25
    gf, _ = initial_gradient(net, data)
    gm, _ = initial_gradient(net, memory)
    fixture_gaps = dict(
        mask=data[1],
        best=data[1].clone(),
        gap=torch.zeros_like(data[2]),
        floor=torch.zeros(len(data[0])),
        proxies=[],
    )
    actual_objective = loss_parts(net, data, fixture_gaps, 0.0)[0]
    actual_blocks = torch.autograd.grad(actual_objective, tuple(net.parameters()))
    actual_gradient = np.concatenate(
        [value.detach().numpy().reshape(-1) for value in actual_blocks]
    )
    objective_residual = float(
        np.max(np.abs(actual_gradient.astype("<f8") - gf.astype("<f8")))
    )
    assert np.array_equal(actual_gradient, gf), (
        "calibration geometry differs from actual training CE+MSE objective"
    )
    alpha = 0.375
    gj, _ = initial_gradient(net, mixed_data(data, memory, alpha))
    residual = float(
        np.max(
            np.abs(
                gj.astype("<f8")
                - ((1 - alpha) * gf.astype("<f8") + alpha * gm.astype("<f8"))
            )
        )
    )
    assert residual < 5e-7
    assert safe_alpha([dict(A=0.0, b=0.0)] * 3)["alpha_nominal"] == 0
    constrained = safe_alpha(
        [dict(A=1.0, b=-0.2), dict(A=4.0, b=-0.1), dict(A=1.0, b=0.01)]
    )
    assert constrained["alpha_nominal"] == 0
    interior = safe_alpha([dict(A=1.0, b=-0.2)] * 3)
    assert (
        abs(interior["alpha_nominal"] - 0.2) < 1e-15
        and abs(interior["alpha_max"] - 0.4) < 1e-15
    )
    fallback = mixed_data(data, memory, 0)
    assert all(
        a.numpy().tobytes() == b.numpy().tobytes() for a, b in zip(fallback, data)
    )
    payload = {
        "requests": [{"cmd": "search", "typed": [1, 0]}],
        "failure": None,
        "values": [1e-18, -1.0],
    }
    raw = directory / "roundtrip.jsonl"
    raw.write_bytes(canonical(payload) + b"\n")
    sealed = seal(raw)
    assert not raw.exists() and read(completed_record(raw)) == payload
    censor = WholeBudget(cpu_ns=0, wall_seconds=60)
    try:
        censor.check()
    except BudgetExceeded as error:
        assert error.reason == "whole_cpu_limit"
    else:
        raise AssertionError("whole CPU cap did not stop before decision")
    value = dict(
        schema="origin158_engine_controls/v1",
        status="implementation_verified",
        sources=producer_identities(),
        alias_normalization=mass,
        initial_full_gradient_affine_max_abs_residual=residual,
        calibration_training_gradient_exact_equal=True,
        calibration_training_gradient_max_abs_residual=objective_residual,
        zero_direction_fallback=True,
        seedwise_nonnegative_b_fallback=True,
        interior_safe_alpha=interior,
        exact_F_target_bytes=True,
        gzip_complete_roundtrip=sealed,
        whole_cpu_typed_censor=True,
        torch_version=torch.__version__,
        threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),
        new_scientific_queries=0,
        new_fits=0,
        new_games=0,
    )
    write(directory / "CONTROLS158.json", value, immutable=True)
    print("ENGINE_CONTROLS158", value["status"], residual, flush=True)
    return value


def run_jobs(function, items, workers):
    if not 1 <= workers <= 2:
        raise ValueError("at mosttwo scientific workers")
    if workers == 1:
        return [function(item) for item in items]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(pool.map(function, items))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "controls",
            "panel",
            "calibrate",
            "prepare",
            "freeze-inputs",
            "teachers",
            "mixtures",
            "export",
            "fits",
            "roots",
            "games",
            "summarize",
        ),
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--lane")
    args = parser.parse_args()
    selected = [args.lane] if args.lane else lanes()
    if any(lane not in lanes() for lane in selected):
        raise ValueError("unknown lane")

    def execute():
        if args.command == "controls":
            return controls()
        if args.command == "panel":
            return generate_panel()
        if args.command == "calibrate":
            return calibrate()
        if args.command == "prepare":
            return prepare()
        if args.command == "freeze-inputs":
            return freeze_inputs()
        if args.command == "teachers":
            return run_jobs(teacher_lane, selected, args.workers)
        if args.command == "mixtures":
            return freeze_mixtures()
        if args.command == "export":
            return run_jobs(export_head_inputs, selected, args.workers)
        if args.command == "fits":
            result = run_jobs(fit_lane, selected, args.workers)
            fit_summary()
            return result
        if args.command == "roots":
            result = run_jobs(root_diagnostic_lane, selected, args.workers)
            root_summary()
            return result
        if args.command == "games":
            specifications = [row for row in game_specs() if row["lane"] in selected]
            result = run_jobs(game_one, specifications, args.workers)
            game_summary()
            return result
        fit_summary()
        root_summary()
        game_summary()
        return analysis_inputs()

    invocation(execute, vars(args), RUN, producer_identities())


if __name__ == "__main__":
    main()
