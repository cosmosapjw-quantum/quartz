#!/usr/bin/env python3
"""Origin152 fresh paired native teachers, actual SmallNet fits and typed games.

Importing this module performs no experiment and imports no historical driver.
CLI stages are separately resumable. Native collection requires the parent's
verified --state152 binary and explicit phase release.
"""

from __future__ import annotations
import argparse, collections, concurrent.futures as cf, copy, datetime
import hashlib, json, math, os, random, resource, select, signal, struct
import subprocess, sys, time, traceback
from pathlib import Path

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
OUT = RUN / "learning152"
BINARY = RUN / "mcts_demo152"
CONTRACT_PATH = D / "EXECUTION_CONTRACT152.json"
INVENTORY_PATH = RUN / "staging/INVENTORY152.json"
SEEDS = (1525101, 1525103)
ARMS = {"B": "baseline", "M": "adaptive"}
ENV = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
for _key in list(ENV):
    if _key.startswith(
        ("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ14", "QUARTZ150_", "QUARTZ151_")
    ):
        ENV.pop(_key)
_TORCH = None
_MODEL_DIGEST_CACHE = {}


class ContractError(RuntimeError):
    pass


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def objsha(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(data)
    os.replace(tmp, path)


def event(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big"
    )


def lanes():
    return [r["lane"] for r in read(INVENTORY_PATH)["settings23"]]


def frozen_model(lane):
    row = next(r for r in read(INVENTORY_PATH)["settings23"] if r["lane"] == lane)
    path = Path(row["smallnet_model_historical150"]["path"])
    if sha(path) != row["smallnet_model_historical150"]["sha256"]:
        raise ContractError("historical model identity changed: " + lane)
    return path


def trained_model(lane, seed=1525101, arm="M"):
    return OUT / "models" / lane / str(seed) / (arm + ".bin")


def panel_roots(lane, split):
    return read(OUT / "PANEL152.json")["lanes"][lane]["splits"][split]


def fnv1a64(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def model_identity(path):
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:8] != b"QZ139MLP":
        raise ContractError("invalid SmallNet header")
    dim, hidden, actions = struct.unpack("<III", raw[8:20])
    expected = 20 + 4 * (
        dim * hidden + hidden + hidden * actions + actions + hidden + 1
    )
    if (dim, hidden) != (256, 32) or len(raw) != expected:
        raise ContractError("invalid SmallNet shape or byte count")
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in _MODEL_DIGEST_CACHE:
        _MODEL_DIGEST_CACHE[digest] = fnv1a64(raw)
    return dict(
        path=str(path),
        sha256=digest,
        bytes=len(raw),
        native_digest=_MODEL_DIGEST_CACHE[digest],
        n_actions=actions,
    )


def feature_bytes(state):
    values = state.get("x256")
    if (
        not isinstance(values, list)
        or len(values) != 256
        or not all(math.isfinite(x) for x in values)
    ):
        raise ContractError("missing/nonfinite native x256")
    return struct.pack("<256f", *values)


def key_bytes(state):
    full = canonical({"config": state["config"], "history": state["history"]})
    semantic = None
    if state["lane"] == "tictactoe":
        board = [0] * 9
        for ply, move in enumerate(state["history"]):
            if not isinstance(move, int) or not 0 <= move < 9 or board[move]:
                raise ContractError("unexpected TicTacToe packed move")
            board[move] = 1 if ply % 2 == 0 else -1
        semantic = canonical({"board": board, "player": state["current_player"]})
    return dict(full=full, feature=feature_bytes(state), semantic=semantic)


def root_keys(state):
    return {
        k: hashlib.sha256(v).hexdigest() if v is not None else None
        for k, v in key_bytes(state).items()
    }


def same_state(left, right, features=True):
    fields = [
        "config",
        "history",
        "current_player",
        "terminal",
        "legal",
        "encoder_revision",
    ]
    if any(left.get(k) != right.get(k) for k in fields):
        raise ContractError("native states differ")
    if features and feature_bytes(left) != feature_bytes(right):
        raise ContractError("native input bytes differ")


class Native:
    """One line-delimited native process; search returns its search dictionary.

    Full receipts remain in last_response/operations and the JSONL log.
    close() returns per-process wait4 resource usage, never a thread-global delta.
    """

    def __init__(self, binary=BINARY, log=None, timeout=60):
        self.binary = Path(binary)
        self.log = Path(log or (OUT / "logs/native.jsonl"))
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.stderr_path = self.log.with_suffix(self.log.suffix + ".stderr")
        self.stderr = self.stderr_path.open("ab")
        self.p = subprocess.Popen(
            [str(self.binary), "--state152"],
            cwd=ROOT,
            env=ENV,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            bufsize=0,
        )
        self.timeout = timeout
        self.buffer = b""
        self.state = None
        self.last_response = None
        self.operations = []
        self.pending = None
        self.closed = None
        self.started = time.perf_counter_ns()
        self.peak_rss_kib = 0
        event(
            self.log, dict(event="spawn", utc=utc(), pid=self.p.pid, binary=str(binary))
        )

    def request(self, obj, deadline=None):
        if self.closed is not None or self.pending is not None:
            raise ContractError("closed process or unanswered native request")
        deadline = min(deadline or float("inf"), time.monotonic() + self.timeout)
        self.pending = obj
        w0, c0 = time.perf_counter_ns(), time.process_time_ns()
        event(self.log, dict(event="request", request=obj))
        self.p.stdin.write(canonical(obj) + b"\n")
        self.p.stdin.flush()
        while b"\n" not in self.buffer:
            left = deadline - time.monotonic()
            if left <= 0:
                event(self.log, dict(event="timeout", request=obj))
                raise TimeoutError("native request deadline: " + obj["cmd"])
            ready, _, _ = select.select([self.p.stdout], [], [], left)
            if not ready:
                continue
            chunk = os.read(self.p.stdout.fileno(), 65536)
            if not chunk:
                raise ContractError(
                    "native stdout closed; see " + str(self.stderr_path)
                )
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        response = json.loads(line)
        self.pending = None
        self.last_response = response
        rec = dict(
            request=obj,
            response=response,
            client_wall_ns=time.perf_counter_ns() - w0,
            client_cpu_ns=time.process_time_ns() - c0,
        )
        self.operations.append(rec)
        event(self.log, dict(event="response", **rec))
        if not response.get("ok"):
            raise ContractError(str(response.get("error", response)))
        return response

    def open(
        self, lane, history=(), initial_options=None, features=True, deadline=None
    ):
        if self.state is not None:
            self.request(
                dict(cmd="close", session_id=self.state["session_id"]), deadline
            )
        self.state = self.request(
            dict(
                cmd="open",
                lane=lane,
                history=list(history),
                initial_options=initial_options or {},
                include_features=features,
            ),
            deadline,
        )
        return self.state

    def inspect(self, features=True, deadline=None):
        self.state = self.request(
            dict(
                cmd="inspect",
                session_id=self.state["session_id"],
                include_features=features,
            ),
            deadline,
        )
        return self.state

    def step(self, move_id, features=False, deadline=None):
        self.state = self.request(
            dict(
                cmd="step",
                session_id=self.state["session_id"],
                state_version=self.state["state_version"],
                action={"move_id": int(move_id)},
                include_features=features,
            ),
            deadline,
        )
        return self.state

    def search(self, arm, model, iters=16, seed=152, deadline=None):
        before = model_identity(model)
        response = self.request(
            dict(
                cmd="search",
                session_id=self.state["session_id"],
                state_version=self.state["state_version"],
                arm=arm,
                model_path=str(model),
                iters=int(iters),
                seed=int(seed),
            ),
            deadline,
        )
        after = model_identity(model)
        if before != after:
            raise ContractError("model changed during native query")
        same_state(self.state, response, features=False)
        result = response["search"]
        if (
            result.get("model_bytes") != before["bytes"]
            or result.get("model_digest") != before["native_digest"]
        ):
            raise ContractError("native model bytes/digest mismatch")
        if result.get("model_digest_kind") != "fnv1a64_noncryptographic_bytes_index":
            raise ContractError("unexpected native digest contract")
        if result.get("n_actions") != before["n_actions"]:
            raise ContractError("native action dimension mismatch")
        if result["requested_iters"] != iters or result["work_tokens_used"] > iters:
            raise ContractError("work cap violated")
        if (
            result["revalidation_forwards"] + result["iterations"]
            != result["work_tokens_used"]
        ):
            raise ContractError("work-token accounting mismatch")
        if result["root_evaluator_calls"] > 1:
            raise ContractError("root evaluator cap violated")
        memory = result["memory"]
        for field in (
            "initial_live_visits",
            "initial_live_w",
            "initial_live_m2",
            "historical_visits_imported",
            "stale_evaluator_hits",
        ):
            if memory[field] != 0:
                raise ContractError("fresh/epoch invariant: " + field)
        result["client_model_identity"] = before
        return result

    def advance_to(self, root):
        target = root["history"]
        old = self.state["history"]
        if target[: len(old)] != old:
            raise ContractError("teacher family is not a forward trajectory")
        for move in target[len(old) :]:
            self.step(move, features=True)
        same_state(self.state, root["state"])

    def close(self):
        if self.closed is not None:
            return self.closed
        if self.state is not None and self.pending is None:
            try:
                self.request(
                    dict(cmd="close", session_id=self.state["session_id"]),
                    time.monotonic() + 2,
                )
            except Exception:
                pass
        try:
            status = Path(f"/proc/{self.p.pid}/status").read_text()
            for line in status.splitlines():
                if line.startswith("VmHWM:"):
                    self.peak_rss_kib = int(line.split()[1])
        except OSError:
            pass
        try:
            self.p.stdin.close()
        except OSError:
            pass
        limit = time.monotonic() + 2
        while True:
            pid, status, usage = os.wait4(self.p.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() >= limit:
                os.kill(self.p.pid, signal.SIGKILL)
                pid, status, usage = os.wait4(self.p.pid, 0)
                break
            time.sleep(0.01)
        self.p.returncode = os.waitstatus_to_exitcode(status)
        self.p.stdout.close()
        self.stderr.close()
        self.closed = dict(
            exit_code=self.p.returncode,
            user_cpu_s=usage.ru_utime,
            system_cpu_s=usage.ru_stime,
            cpu_ns=round((usage.ru_utime + usage.ru_stime) * 1e9),
            peak_rss_kib=max(self.peak_rss_kib, usage.ru_maxrss),
            wall_ns=time.perf_counter_ns() - self.started,
            unanswered_request=self.pending,
        )
        event(self.log, dict(event="exit", **self.closed))
        return self.closed


def ensure_plan():
    path = OUT / "PLAN152.json"
    contract = read(CONTRACT_PATH)
    binding = dict(
        contract_sha256=sha(CONTRACT_PATH),
        binary_sha256=sha(BINARY),
        source_base="58a044e2588a81ae21e9c52a808b80a93ad117ea",
        lanes=lanes(),
        frozen_models={lane: model_identity(frozen_model(lane)) for lane in lanes()},
    )
    if path.exists():
        plan = read(path)
        if plan["binding"] != binding:
            raise ContractError("frozen plan input/binary changed")
        return plan
    plan = dict(
        schema="origin152_learning_plan/v1",
        utc=utc(),
        binding=binding,
        contract=contract,
        implementation_sha256=sha(__file__),
        panel_generator="sha256-big-endian64-v1; depths2+(ordinal%3)..+3; uniform typed legal",
        split_generation_order=["play", "calibration", "test", "train"],
        symmetry_exclusion=False,
        terminal_bootstrap_distinction=True,
    )
    save(path, plan)
    return plan


def validate_panel(panel):
    targets = {"train": 32, "calibration": 8, "test": 8, "play": 2}
    for lane, entry in panel["lanes"].items():
        seen = {k: {} for k in ("full", "feature", "semantic")}
        for split, count in targets.items():
            roots = entry["splits"][split]
            if len(roots) != count:
                raise ContractError(
                    f"panel shortfall {lane}/{split}: {len(roots)} != {count}"
                )
            for root in roots:
                if root["state"]["terminal"]:
                    raise ContractError("terminal panel root")
                if root["keys"] != root_keys(root["state"]):
                    raise ContractError("panel key does not bind actual state")
                for kind, value in key_bytes(root["state"]).items():
                    if value is None:
                        continue
                    if value in seen[kind]:
                        raise ContractError(
                            f"panel alias {lane}/{kind}: {split} vs {seen[kind][value]}"
                        )
                    seen[kind][value] = split
            if split == "train" and len({r["family_id"] for r in roots}) < 8:
                raise ContractError("insufficient independent train episode families")
    return True


def panel_lane(lane):
    output = OUT / "panel_lanes" / (lane + ".json")
    if output.exists():
        return read(output)
    native = Native(log=OUT / "logs/panel" / (lane + ".jsonl"))
    entry = dict(lane=lane, splits={}, rejections=[], generation_calls=0)
    seen = {kind: set() for kind in ("full", "feature", "semantic")}
    targets = {"play": 2, "calibration": 8, "test": 8, "train": 32}
    try:
        for split, target in targets.items():
            roots = []
            for ordinal in range(512):
                if len(roots) == target:
                    break
                family = f"{lane}:{split}:{ordinal}"
                seed = stable_seed("origin152-panel-v1", lane, split, ordinal)
                rng = random.Random(seed)
                state = native.open(lane, [], features=True)
                start_depth = 2 + ordinal % 3
                end_depth = start_depth + (0 if split == "play" else 3)
                for depth in range(end_depth + 1):
                    if state["terminal"]:
                        entry["rejections"].append(
                            dict(family=family, depth=depth, reason="native_terminal")
                        )
                        break
                    if depth >= start_depth and len(roots) < target:
                        actual = key_bytes(state)
                        conflicts = [
                            k
                            for k, v in actual.items()
                            if v is not None and v in seen[k]
                        ]
                        if conflicts:
                            entry["rejections"].append(
                                dict(
                                    family=family,
                                    depth=depth,
                                    reason="duplicate_or_heldout_alias",
                                    keys=conflicts,
                                )
                            )
                        else:
                            root = dict(
                                id=f"{family}:{depth}",
                                family_id=family,
                                split=split,
                                episode_ordinal=ordinal,
                                panel_seed=seed,
                                initial_options={},
                                history=list(state["history"]),
                                keys=root_keys(state),
                                state=copy.deepcopy(state),
                            )
                            roots.append(root)
                            for kind, value in actual.items():
                                if value is not None:
                                    seen[kind].add(value)
                    if depth == end_depth or len(roots) == target:
                        break
                    legal = sorted(
                        state["legal"], key=lambda m: (m["move_id"], m["policy_idx"])
                    )
                    move = legal[rng.randrange(len(legal))]["move_id"]
                    state = native.step(move, features=True)
                if len(roots) == target:
                    break
            entry["splits"][split] = roots
            if len(roots) != target:
                entry["status"] = "blocked_shortfall"
                entry["shortfall"] = dict(
                    split=split, expected=target, actual=len(roots)
                )
                save(output, entry)
                raise ContractError(str(entry["shortfall"]))
        if any(op["request"]["cmd"] == "search" for op in native.operations):
            raise ContractError("panel construction invoked model/search")
        entry["generation_calls"] = len(native.operations)
        entry["evaluator_calls"] = 0
        entry["status"] = "completed"
        validate_panel({"lanes": {lane: entry}})
    finally:
        entry["native_process"] = native.close()
    save(output, entry)
    return entry


def run_panel(selected):
    ensure_plan()
    if set(selected) != set(lanes()):
        raise ContractError("freeze all23 panel before teacher collection")
    result = {lane: panel_lane(lane) for lane in selected}
    panel = dict(
        schema="origin152_panel/v1",
        utc=utc(),
        plan_sha256=sha(OUT / "PLAN152.json"),
        generation="native rules only; no evaluator/search",
        lanes=result,
    )
    validate_panel(panel)
    path = OUT / "PANEL152.json"
    if path.exists():
        old = read(path)
        if old["lanes"] != panel["lanes"]:
            raise ContractError("frozen panel changed")
        return old
    save(path, panel)
    print("PANEL152", len(result), "32/8/8/2", sha(path), flush=True)
    return panel


def teacher_target(state, result):
    if state["terminal"]:
        raise ContractError("teacher panel root is terminal")
    legal = state["legal"]
    by_id = {m["move_id"]: m for m in legal}
    entries = {}
    for item in result["policy"]:
        move = item["move_id"]
        if (
            move not in by_id
            or item["policy_idx"] != by_id[move]["policy_idx"]
            or move in entries
        ):
            raise ContractError("search policy lost typed identity")
        if item["visits"] < 0 or not math.isfinite(item["prob"]) or item["prob"] < 0:
            raise ContractError("invalid fresh policy payload")
        entries[move] = item
    counts = [entries.get(m["move_id"], {}).get("visits", 0) for m in legal]
    total = sum(counts)
    if total > 0:
        policy = [n / total for n in counts]
        returned = [entries.get(m["move_id"], {}).get("prob", 0.0) for m in legal]
        if max(abs(a - b) for a, b in zip(policy, returned)) > 2e-5:
            raise ContractError(
                "native policy includes nonfresh or incompatible counts"
            )
        target_type = "fresh_visits_temperature1"
    else:
        if not result.get("fallback_type"):
            raise ContractError("zero fresh visits without declared fallback")
        policy = [entries.get(m["move_id"], {}).get("prob", 0.0) for m in legal]
        target_type = result["policy_target_type"]
    value = result["root_value"]
    if abs(sum(policy) - 1) > 2e-5 or not math.isfinite(value) or abs(value) > 1.00001:
        raise ContractError("invalid teacher target normalization/value")
    value_type = result["value_target_type"]
    if value_type == "native_terminal_exact":
        raise ContractError("nonterminal root advertised terminal outcome")
    if value_type not in ("fresh_backup_mean", "current_epoch_leaf_value"):
        raise ContractError("undeclared nonterminal target type: " + str(value_type))
    return dict(
        x=list(state["x256"]),
        legal=[m["policy_idx"] for m in legal],
        typed_legal=legal,
        policy=policy,
        value=float(value),
        weight=1.0,
        fresh_visits=counts,
        fresh_visits_total=total,
        policy_target_type=target_type,
        native_policy_target_type=result["policy_target_type"],
        fallback_type=result.get("fallback_type"),
        value_target_type=value_type,
        value_perspective="current_player_at_queried_state",
    )


def teacher_lane(lane):
    plan = ensure_plan()
    panel = read(OUT / "PANEL152.json")
    validate_panel(panel)
    path = OUT / "teachers" / (lane + ".json")
    binding = dict(
        panel_sha256=sha(OUT / "PANEL152.json"),
        plan_sha256=sha(OUT / "PLAN152.json"),
        teacher_model=model_identity(frozen_model(lane)),
        teacher_tokens=32,
    )
    if path.exists():
        old = read(path)
        if old["binding"] != binding or len(old["queries"]) != 96:
            raise ContractError("teacher resume binding/count changed")
        return dict(lane=lane, status="reused", queries=96, path=str(path))
    roots_by_split = panel["lanes"][lane]["splits"]
    result = dict(
        schema="origin152_teachers/v1",
        lane=lane,
        binding=binding,
        queries=[],
        episode_receipts=[],
        utc=utc(),
    )
    clients = {
        arm: Native(log=OUT / "logs/teachers" / lane / (arm + ".jsonl")) for arm in ARMS
    }
    try:
        for split in ("train", "calibration", "test"):
            grouped = collections.defaultdict(list)
            for root in roots_by_split[split]:
                grouped[root["family_id"]].append(root)
            for family, roots in grouped.items():
                ep_path = (
                    OUT
                    / "teachers/episodes"
                    / lane
                    / (family.replace(":", "_") + ".json")
                )
                if ep_path.exists():
                    episode = read(ep_path)
                    if episode["binding"] != binding:
                        raise ContractError("teacher episode input changed")
                    result["queries"].extend(episode["queries"])
                    result["episode_receipts"].append(str(ep_path))
                    continue
                episode = dict(family=family, split=split, binding=binding, queries=[])
                for native in clients.values():
                    native.open(
                        lane,
                        roots[0]["history"],
                        roots[0]["initial_options"],
                        features=True,
                    )
                    same_state(native.state, roots[0]["state"])
                for index, root in enumerate(roots):
                    seed = stable_seed("origin152-teacher-v1", root["id"])
                    for native in clients.values():
                        native.advance_to(root)
                    order = ("B", "M") if index % 2 == 0 else ("M", "B")
                    for arm in order:
                        native = clients[arm]
                        search = native.search(
                            ARMS[arm], frozen_model(lane), iters=32, seed=seed
                        )
                        target = teacher_target(native.state, search)
                        query = dict(
                            root_id=root["id"],
                            family_id=family,
                            split=split,
                            arm=arm,
                            seed=seed,
                            keys=root["keys"],
                            history=root["history"],
                            target=target,
                            search=search,
                            operation=copy.deepcopy(native.operations[-1]),
                        )
                        episode["queries"].append(query)
                save(ep_path, episode)
                result["queries"].extend(episode["queries"])
                result["episode_receipts"].append(str(ep_path))
    finally:
        result["native_processes"] = {
            arm: native.close() for arm, native in clients.items()
        }
    expected = {
        (r["id"], arm)
        for split in ("train", "calibration", "test")
        for r in roots_by_split[split]
        for arm in ARMS
    }
    found = {(q["root_id"], q["arm"]) for q in result["queries"]}
    if len(result["queries"]) != 96 or found != expected:
        raise ContractError("incomplete or duplicate teacher pairs")
    for split in ("train", "calibration", "test"):
        records = {
            (q["root_id"], q["arm"]): q
            for q in result["queries"]
            if q["split"] == split
        }
        for root in roots_by_split[split]:
            if records[(root["id"], "B")]["keys"] != records[(root["id"], "M")]["keys"]:
                raise ContractError("paired teacher input mismatch")
    result["status"] = "completed"
    save(path, result)
    print("TEACHER152", lane, 96, flush=True)
    return dict(lane=lane, status="completed", queries=96, path=str(path))


def torch_runtime():
    global _TORCH
    if _TORCH is None:
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            os.environ[key] = "1"
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            if torch.get_num_interop_threads() != 1:
                raise
        _TORCH = torch
    return _TORCH


def Net(actions):
    torch = torch_runtime()

    class SmallNet152(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = torch.nn.Linear(256, 32)
            self.policy = torch.nn.Linear(32, actions)
            self.value = torch.nn.Linear(32, 1)

        def forward(self, x):
            hidden = torch.relu(self.hidden(x))
            return self.policy(hidden), torch.tanh(self.value(hidden)).squeeze(-1)

    return SmallNet152()


def weights(net):
    return [
        net.hidden.weight,
        net.hidden.bias,
        net.policy.weight,
        net.policy.bias,
        net.value.weight,
        net.value.bias,
    ]


def bytes_net(net, actions):
    return (
        b"QZ139MLP"
        + struct.pack("<III", 256, 32, actions)
        + b"".join(
            w.detach().cpu().numpy().astype("<f4").tobytes() for w in weights(net)
        )
    )


def load_net(path, actions=None):
    torch = torch_runtime()
    import numpy as np

    raw = Path(path).read_bytes()
    identity = model_identity(path)
    actions = identity["n_actions"] if actions is None else actions
    if actions != identity["n_actions"]:
        raise ContractError("model action dimension mismatch")
    data = np.frombuffer(raw[20:], dtype="<f4")
    net = Net(actions)
    offset = 0
    with torch.no_grad():
        for parameter in weights(net):
            size = parameter.numel()
            parameter.copy_(
                torch.from_numpy(
                    data[offset : offset + size].copy().reshape(tuple(parameter.shape))
                )
            )
            offset += size
    if offset != len(data) or not bool(
        torch.isfinite(torch.cat([p.flatten() for p in net.parameters()])).all()
    ):
        raise ContractError("nonfinite model or trailing model data")
    return net


def tensors(rows, actions):
    torch = torch_runtime()
    if not rows:
        raise ContractError("empty training data")
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    mask = torch.zeros((len(rows), actions), dtype=torch.bool)
    policy = torch.zeros((len(rows), actions), dtype=torch.float32)
    value = torch.tensor([r["value"] for r in rows], dtype=torch.float32)
    for i, row in enumerate(rows):
        if len(row["legal"]) != len(row["policy"]):
            raise ContractError("policy/legal length mismatch")
        for action, probability in zip(row["legal"], row["policy"]):
            if not 0 <= action < actions:
                raise ContractError("policy coordinate outside dimension")
            mask[i, action] = True
            policy[i, action] += probability
    if (
        not bool(mask.any(1).all())
        or not bool(torch.isfinite(x).all())
        or not bool(torch.isfinite(policy).all())
    ):
        raise ContractError("invalid tensors")
    if not bool(
        torch.allclose(policy.sum(1), torch.ones(len(rows)), atol=2e-5, rtol=0)
    ):
        raise ContractError("policy mass not normalized")
    if (
        bool((policy < 0).any())
        or not bool(torch.isfinite(value).all())
        or bool((value.abs() > 1.00001).any())
    ):
        raise ContractError("invalid value/policy targets")
    return x, mask, policy, value


def loss_parts(net, data):
    torch = torch_runtime()
    x, mask, policy, value = data
    logits, prediction = net(x)
    logprob = torch.log_softmax(logits.masked_fill(~mask, -1e9), 1)
    ce = -(policy.detach() * logprob).sum(1)
    mse = (prediction - value.detach()).square()
    loss = (ce + mse).mean()
    if not bool(torch.isfinite(loss)):
        raise ContractError("nonfinite training loss")
    return loss, ce.mean(), mse.mean()


def measure(net, data):
    torch = torch_runtime()
    with torch.no_grad():
        loss, ce, mse = loss_parts(net, data)
    return dict(loss=float(loss), ce=float(ce), mse=float(mse))


def actual_fit(net, data, updates=48, lr=0.08):
    torch = torch_runtime()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    original = [p.detach().clone() for p in net.parameters()]
    curve = [dict(step=0, **measure(net, data))]
    steps = []
    w0, c0 = time.perf_counter_ns(), time.process_time_ns()
    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        begin = time.process_time_ns()
        loss, _, _ = loss_parts(net, data)
        loss.backward()
        grads = [p.grad for p in net.parameters()]
        if any(g is None or not bool(torch.isfinite(g).all()) for g in grads):
            raise ContractError("absent/nonfinite actual gradients")
        grad_l2 = math.sqrt(
            sum(float(g.detach().double().square().sum()) for g in grads)
        )
        optimizer.step()
        if not all(bool(torch.isfinite(p).all()) for p in net.parameters()):
            raise ContractError("nonfinite updated weights")
        steps.append(
            dict(
                step=step + 1,
                objective=float(loss.detach()),
                gradient_l2=grad_l2,
                backward_passes=1,
                optimizer_updates=1,
                cpu_ns=time.process_time_ns() - begin,
            )
        )
        if (step + 1) % 8 == 0 or step + 1 == updates:
            curve.append(dict(step=step + 1, **measure(net, data)))
    delta = [(p.detach() - old).double() for p, old in zip(net.parameters(), original)]
    return dict(
        steps=updates,
        updates=updates,
        lr=lr,
        optimizer="torch.optim.SGD",
        parameter_delta_l2=math.sqrt(sum(float(d.square().sum()) for d in delta)),
        parameter_delta_max=max(float(d.abs().max()) for d in delta),
        changed_parameters=sum(int((d != 0).sum()) for d in delta),
        curve=curve,
        step_receipts=steps,
        train_cpu_ns=time.process_time_ns() - c0,
        train_wall_ns=time.perf_counter_ns() - w0,
        training_update_forward_rows=updates * len(data[0]),
        backward_passes=updates,
        optimizer_updates=updates,
    )


def write_model(path, net, actions):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = bytes_net(net, actions)
    if path.exists() and path.read_bytes() != payload:
        raise ContractError(
            "existing completed model has different bytes: " + str(path)
        )
    tmp = path.with_name(path.name + ".partial")
    tmp.write_bytes(payload)
    if bytes_net(load_net(tmp, actions), actions) != payload:
        raise ContractError("binary roundtrip changed bytes")
    os.replace(tmp, path)
    return model_identity(path)


def check_inference(net, state, search):
    torch = torch_runtime()
    native = search["root_evaluation"]
    legal = state["legal"]
    unique = sorted({m["policy_idx"] for m in legal})
    counts = collections.Counter(m["policy_idx"] for m in legal)
    with torch.no_grad():
        logits, value = net(torch.tensor([state["x256"]], dtype=torch.float32))
        probabilities = torch.softmax(logits[0, unique], 0).tolist()
    expected = dict(zip(unique, probabilities))
    supplied = {entry["move_id"]: entry for entry in native["policy"]}
    if set(supplied) != {m["move_id"] for m in legal}:
        raise ContractError("native root evaluation typed support differs")
    policy_error = max(
        abs(
            supplied[m["move_id"]]["prob"]
            - expected[m["policy_idx"]] / counts[m["policy_idx"]]
        )
        for m in legal
    )
    value_error = abs(float(value[0]) - native["value"])
    if policy_error > 2e-5 or value_error > 2e-5:
        raise ContractError(
            f"native/Python inference mismatch policy={policy_error}, value={value_error}"
        )
    return dict(
        policy_max_abs_error=policy_error,
        value_abs_error=value_error,
        absolute_tolerance=2e-5,
        root_source=native["source"],
        raw_value_python=float(value[0]),
        raw_value_native=native["value"],
    )


def fit_lane(lane):
    ensure_plan()
    torch = torch_runtime()
    teachers_path = OUT / "teachers" / (lane + ".json")
    teachers = read(teachers_path)
    panel = read(OUT / "PANEL152.json")
    actions = teachers["binding"]["teacher_model"]["n_actions"]
    data = {
        (split, arm): tensors(
            [
                q["target"]
                for q in teachers["queries"]
                if q["split"] == split and q["arm"] == arm
            ],
            actions,
        )
        for split in ("train", "calibration", "test")
        for arm in ARMS
    }
    model_records = []
    first_root = panel["lanes"][lane]["splits"]["train"][0]
    check_root = panel["lanes"][lane]["splits"]["calibration"][0]
    epoch_path = OUT / "epochs" / (lane + ".json")
    inference_client = Native(log=OUT / "logs/inference" / (lane + ".jsonl"))
    try:
        for seed in SEEDS:
            torch.manual_seed(seed)
            initial = Net(actions)
            init_path = OUT / "models" / lane / str(seed) / "init.bin"
            initial_id = write_model(init_path, initial, actions)
            for arm in ARMS:
                path = trained_model(lane, seed, arm)
                receipt_path = path.with_suffix(".fit.json")
                binding = dict(
                    panel_sha256=sha(OUT / "PANEL152.json"),
                    teacher_file_sha256=sha(teachers_path),
                    initial_sha256=initial_id["sha256"],
                    contract_sha256=sha(CONTRACT_PATH),
                    lane=lane,
                    seed=seed,
                    arm=arm,
                )
                if receipt_path.exists():
                    receipt = read(receipt_path)
                    if receipt["fit_identity"] != binding or receipt[
                        "final_sha256"
                    ] != sha(path):
                        raise ContractError("fit resume identity changed")
                    if arm == "M" and seed == SEEDS[0] and not epoch_path.exists():
                        raise ContractError(
                            "completed fit lacks its same-fit epoch fixture"
                        )
                    model_records.append(receipt)
                    continue
                net = copy.deepcopy(initial)
                if bytes_net(net, actions) != bytes_net(initial, actions):
                    raise ContractError("matched initialization changed")
                epoch_client = None
                before_epoch = None
                if arm == "M" and seed == SEEDS[0]:
                    epoch_client = Native(log=OUT / "logs/epochs" / (lane + ".jsonl"))
                    epoch_client.open(
                        lane,
                        first_root["history"],
                        first_root["initial_options"],
                        features=True,
                    )
                    before_epoch = epoch_client.search(
                        "adaptive", init_path, iters=16, seed=stable_seed("epoch", lane)
                    )
                try:
                    fit = actual_fit(net, data[("train", arm)], updates=48, lr=0.08)
                    final_id = write_model(path, net, actions)
                    alias_init = final_id["sha256"] == initial_id["sha256"]
                    if epoch_client is not None:
                        after_epoch = epoch_client.search(
                            "adaptive", path, iters=16, seed=stable_seed("epoch", lane)
                        )
                        memory = after_epoch["memory"]
                        epoch_ok = (
                            not alias_init
                            and memory["epoch_forks"] > 0
                            and memory["revalidated_nodes"] > 0
                            and memory["stale_evaluator_hits"] == 0
                        )
                        epoch = dict(
                            schema="origin152_actual_fit_epoch/v1",
                            lane=lane,
                            initial_sha256=initial_id["sha256"],
                            final_sha256=final_id["sha256"],
                            model_alias_init=alias_init,
                            actual_fit_updates=48,
                            same_state_keys=first_root["keys"],
                            before=before_epoch,
                            after=after_epoch,
                            status="implementation_verified"
                            if epoch_ok
                            else "unverified_alias_or_no_revalidation",
                            fit_identity=binding,
                        )
                        epoch["native_process"] = epoch_client.close()
                        epoch_client = None
                        save(epoch_path, epoch)
                        if not alias_init and not epoch_ok:
                            raise ContractError(
                                "actual model change failed epoch revalidation"
                            )
                    inference_client.open(
                        lane,
                        check_root["history"],
                        check_root["initial_options"],
                        features=True,
                    )
                    native_check = inference_client.search(
                        "baseline",
                        path,
                        iters=1,
                        seed=stable_seed("inference", lane, seed, arm),
                    )
                    inference = check_inference(
                        net, inference_client.state, native_check
                    )
                    heldout = {
                        f"{split}_{target_arm}": measure(net, data[(split, target_arm)])
                        for split in ("calibration", "test")
                        for target_arm in ARMS
                    }
                    receipt = dict(
                        schema="origin152_fit/v1",
                        status="completed",
                        lane=lane,
                        seed=seed,
                        arm=arm,
                        model_path=str(path),
                        fit_identity=binding,
                        initial_sha256=initial_id["sha256"],
                        final_sha256=final_id["sha256"],
                        model_alias_init=alias_init,
                        model_bytes=final_id["bytes"],
                        native_digest=final_id["native_digest"],
                        heldout_fixed_diagnostics=heldout,
                        inference=inference,
                        inference_search=native_check,
                        torch_version=torch.__version__,
                        python=sys.version,
                        torch_threads=torch.get_num_threads(),
                        selection="fixed_final_update",
                        train_distinct_inputs=len(data[("train", arm)][0]),
                        **fit,
                    )
                    save(receipt_path, receipt)
                    model_records.append(receipt)
                    print(
                        "FIT152",
                        lane,
                        seed,
                        arm,
                        receipt["parameter_delta_l2"],
                        flush=True,
                    )
                finally:
                    if epoch_client is not None:
                        epoch_client.close()
    finally:
        inference_stats = inference_client.close()
    alias_groups = collections.defaultdict(list)
    for receipt in model_records:
        alias_groups[receipt["final_sha256"]].append([receipt["seed"], receipt["arm"]])
    result = dict(
        lane=lane,
        status="completed",
        fits=model_records,
        model_alias_groups=dict(alias_groups),
        epoch_fixture=str(epoch_path),
        inference_process=inference_stats,
    )
    save(OUT / "models" / lane / "LANE152.json", result)
    return dict(
        lane=lane,
        status="completed",
        fits=len(model_records),
        first_M_model=str(trained_model(lane)),
        epoch_status=read(epoch_path)["status"],
    )


def outcome_record(state, candidate_player, stop_reason):
    if state["terminal"]:
        first = state["outcome_first"]
        if first not in (-1, 0, 1):
            raise ContractError("native terminal result outside win/draw/loss")
        if state.get("metadata", {}).get("japanese_cycle_void", False):
            if first != 0:
                raise ContractError(
                    "Japanese cycle-void marker conflicts with native scalar"
                )
            return dict(
                status="void",
                terminal=True,
                outcome_first=None,
                candidate_outcome=None,
                raw_native_outcome_first=first,
                stop_reason="native_japanese_cycle_void",
            )
        return dict(
            status="completed",
            terminal=True,
            outcome_first=first,
            candidate_outcome=first * candidate_player,
            stop_reason="native_terminal",
        )
    return dict(
        status="censored",
        terminal=False,
        outcome_first=None,
        candidate_outcome=None,
        stop_reason=stop_reason,
    )


def game_specs(selected, kind="all"):
    specs = []
    for lane in selected:
        for opening_index, opening in enumerate(panel_roots(lane, "play")):
            if kind in ("all", "weight"):
                for seed in SEEDS:
                    for candidate_player in (1, -1):
                        specs.append(
                            dict(
                                kind="weight",
                                lane=lane,
                                opening_index=opening_index,
                                opening=opening,
                                seed=seed,
                                candidate_player=candidate_player,
                            )
                        )
            if kind in ("all", "search"):
                for candidate_player in (1, -1):
                    specs.append(
                        dict(
                            kind="search",
                            lane=lane,
                            opening_index=opening_index,
                            opening=opening,
                            seed=0,
                            candidate_player=candidate_player,
                        )
                    )
    return specs


def game_id(spec):
    color = "plus" if spec["candidate_player"] == 1 else "minus"
    return f"{spec['kind']}_{spec['lane']}_o{spec['opening_index']}_s{spec['seed']}_{color}"


def model_pair_scope(kind, identities):
    aliases = len({record["sha256"] for record in identities.values()}) == 1
    null_control = kind == "weight" and aliases
    return dict(
        model_sha256_by_side={
            str(side): record["sha256"] for side, record in identities.items()
        },
        model_pair_is_byte_alias=aliases,
        alias_null_control=null_control,
        strength_credit_eligible=not null_control,
    )


def invalidate_failed_exit(result, exit_code):
    result["native_exit_valid"] = exit_code == 0
    if exit_code != 0 and result.get("candidate_outcome") is not None:
        result["raw_terminal_before_failed_exit"] = {
            k: result.get(k)
            for k in (
                "status",
                "terminal",
                "outcome_first",
                "candidate_outcome",
                "stop_reason",
            )
        }
        result.update(
            status="error",
            candidate_outcome=None,
            outcome_first=None,
            stop_reason="nonzero_native_exit_after_terminal",
            native_exit_code=exit_code,
        )
    return result


def count_answered_evaluations(operations, pending):
    known, unknown = 0, 0
    for operation in operations:
        if operation["request"]["cmd"] != "search":
            continue
        value = operation["response"].get("search", {}).get("evaluator_calls")
        if isinstance(value, int) and value >= 0:
            known += value
        else:
            unknown += 1
    inflight = pending is not None and pending.get("cmd") == "search"
    return dict(
        answered_physical_evaluator_calls=known,
        unreported_answered_search_calls=unknown,
        inflight_evaluator_calls=None if inflight else 0,
        physical_evaluator_calls_unknown=bool(unknown or inflight),
        complete_physical_evaluator_calls=None if unknown or inflight else known,
    )


def game_one(spec):
    ident = game_id(spec)
    lane = spec["lane"]
    path = OUT / "games" / spec["kind"] / (ident + ".json")
    candidate = spec["candidate_player"]
    models = (
        {1: frozen_model(lane), -1: frozen_model(lane)}
        if spec["kind"] == "search"
        else {
            candidate: trained_model(lane, spec["seed"], "M"),
            -candidate: trained_model(lane, spec["seed"], "B"),
        }
    )
    binding = dict(
        panel_sha256=sha(OUT / "PANEL152.json"),
        plan_sha256=sha(OUT / "PLAN152.json"),
        model_identities={
            str(side): model_identity(model) for side, model in models.items()
        },
        kind=spec["kind"],
        lane=lane,
        opening_id=spec["opening"]["id"],
        seed=spec["seed"],
        candidate_player=candidate,
        game_tokens=16,
        game_runner_sha256=sha(__file__),
    )
    if path.exists():
        old = read(path)
        if old["binding"] != binding:
            raise ContractError("game resume binding changed")
        return dict(
            id=ident,
            status=old["status"],
            candidate_outcome=old["candidate_outcome"],
            kind=spec["kind"],
            lane=lane,
            reused=True,
        )
    if spec["kind"] == "weight":
        for model in models.values():
            receipt = read(model.with_suffix(".fit.json"))
            if (
                receipt["status"] != "completed"
                or receipt["final_sha256"] != sha(model)
                or receipt["updates"] != 48
            ):
                raise ContractError("game lacks verified actual fitted model")
    native = Native(log=OUT / "logs/games" / (ident + ".jsonl"))
    result = dict(
        schema="origin152_game/v1",
        id=ident,
        binding=binding,
        spec=spec,
        moves=[],
        overlap_encounters=[],
        utc=utc(),
        status="running",
        candidate_outcome=None,
        outcome_first=None,
    )
    result.update(model_pair_scope(spec["kind"], binding["model_identities"]))
    comparison = {
        split: {k: set() for k in ("full", "feature", "semantic")}
        for split in ("train", "calibration", "test")
    }
    for split in comparison:
        for root in panel_roots(lane, split):
            for key, value in root["keys"].items():
                if value is not None:
                    comparison[split][key].add(value)
    start = time.perf_counter_ns()
    deadline = time.monotonic() + 180
    state = None
    try:
        opening = spec["opening"]
        state = native.open(
            lane,
            opening["history"],
            opening["initial_options"],
            features=True,
            deadline=deadline,
        )
        same_state(state, opening["state"])
        is_go = lane.startswith("go") and not lane.startswith("gomoku")
        cap = 128 if is_go else 120
        for ply in range(cap):
            if state["terminal"]:
                break
            if time.monotonic() >= deadline:
                break
            keys = root_keys(state)
            matches = {
                split: [
                    k
                    for k, value in keys.items()
                    if value is not None and value in table[k]
                ]
                for split, table in comparison.items()
            }
            if any(matches.values()):
                result["overlap_encounters"].append(
                    dict(extra_ply=ply, keys=keys, matches=matches)
                )
            side = state["current_player"]
            arm = (
                "adaptive"
                if spec["kind"] == "search" and side == candidate
                else "baseline"
            )
            seed = stable_seed(
                "origin152-game-v1",
                lane,
                spec["opening_index"],
                spec["seed"],
                side,
                ply,
            )
            search = native.search(
                arm, models[side], iters=16, seed=seed, deadline=deadline
            )
            chosen = search["chosen"]
            found = [
                m
                for m in state["legal"]
                if m["move_id"] == chosen["move_id"]
                and m["policy_idx"] == chosen["policy_idx"]
            ]
            if len(found) != 1:
                raise ContractError("search chose illegal/ambiguous typed move")
            result["moves"].append(
                dict(
                    extra_ply=ply,
                    current_player=side,
                    arm=arm,
                    state_keys=keys,
                    chosen=chosen,
                    search=search,
                    full_history=list(state["history"]),
                )
            )
            state = native.step(chosen["move_id"], features=True, deadline=deadline)
        reason = "wall_limit" if time.monotonic() >= deadline else "ply_limit"
        result.update(outcome_record(state, candidate, reason))
    except TimeoutError as exc:
        result.update(
            status="censored",
            terminal=False,
            outcome_first=None,
            candidate_outcome=None,
            stop_reason="native_request_timeout",
            error=str(exc),
        )
    except Exception as exc:
        result.update(
            status="error",
            terminal=bool(state and state["terminal"]),
            outcome_first=None,
            candidate_outcome=None,
            stop_reason="execution_error",
            error=str(exc),
            traceback=traceback.format_exc(),
        )
    finally:
        result["native_process"] = native.close()
        result["complete_game_wall_ns"] = time.perf_counter_ns() - start
        result["last_state"] = state
    invalidate_failed_exit(result, result["native_process"]["exit_code"])
    result.update(count_answered_evaluations(native.operations, native.pending))
    result["native_operations_log"] = dict(
        path=str(native.log),
        sha256=sha(native.log),
        answered_operations=len(native.operations),
    )
    save(path, result)
    print(
        "GAME152",
        ident,
        result["status"],
        result["candidate_outcome"],
        len(result["moves"]),
        flush=True,
    )
    return dict(
        id=ident,
        status=result["status"],
        candidate_outcome=result["candidate_outcome"],
        kind=spec["kind"],
        lane=lane,
    )


def timed_job(function, argument):
    wall0, cpu0 = time.perf_counter_ns(), time.process_time_ns()
    children0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    result = function(argument)
    children1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    child_cpu = (
        children1.ru_utime
        + children1.ru_stime
        - children0.ru_utime
        - children0.ru_stime
    )
    own_cpu = time.process_time_ns() - cpu0
    result["job_cost"] = dict(
        worker_cpu_ns=own_cpu,
        reaped_children_cpu_ns=round(child_cpu * 1e9),
        process_tree_cpu_ns=own_cpu + round(child_cpu * 1e9),
        wall_ns=time.perf_counter_ns() - wall0,
        worker_hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        semantics="worker plus reaped native children; native subtotals overlap and must not be added again",
    )
    return result


def parallel_jobs(function, arguments, stage, workers=2):
    if not 1 <= workers <= 2:
        raise ContractError("pipeline worker ceiling is2")
    started = time.perf_counter_ns()
    results, failures = [], []
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(timed_job, function, arg): arg for arg in arguments}
        for future in cf.as_completed(futures):
            arg = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                failures.append(
                    dict(argument=arg, error=str(exc), traceback=traceback.format_exc())
                )
                print("FAILED152", stage, str(arg)[:200], str(exc), flush=True)
    record = dict(
        stage=stage,
        utc=utc(),
        wall_ns=time.perf_counter_ns() - started,
        results=results,
        failures=failures,
        workers=workers,
    )
    save(
        OUT
        / "phase_runs"
        / (
            stage
            + "_"
            + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
            + ".json"
        ),
        record,
    )
    if failures:
        raise ContractError(
            f"{stage}: {len(failures)} job failures; completed jobs preserved"
        )
    return results


def summarize():
    summary = dict(
        schema="origin152_learning_summary/v1",
        utc=utc(),
        lanes={},
        games={},
        interpretation="finite paired pilot; opening families define dependence; censors are null",
    )
    for lane in lanes():
        item = {}
        teacher_path = OUT / "teachers" / (lane + ".json")
        if teacher_path.exists():
            teachers = read(teacher_path)
            pairs = collections.defaultdict(dict)
            for query in teachers["queries"]:
                pairs[query["root_id"]][query["arm"]] = query
            values, policy_tv = [], []
            for pair in pairs.values():
                if set(pair) == {"B", "M"}:
                    left, right = pair["B"]["target"], pair["M"]["target"]
                    values.append(abs(left["value"] - right["value"]))
                    policy_tv.append(
                        0.5
                        * sum(
                            abs(a - b) for a, b in zip(left["policy"], right["policy"])
                        )
                    )
            item["teachers"] = dict(
                queries=len(teachers["queries"]),
                paired_roots=len(pairs),
                policy_tv_mean=sum(policy_tv) / len(policy_tv) if policy_tv else None,
                value_abs_difference_mean=sum(values) / len(values) if values else None,
                changed_policy_pairs=sum(x > 1e-7 for x in policy_tv),
                evaluator_calls_by_arm={
                    arm: sum(
                        q["search"]["evaluator_calls"]
                        for q in teachers["queries"]
                        if q["arm"] == arm
                    )
                    for arm in ARMS
                },
                restored_nodes_by_arm={
                    arm: sum(
                        q["search"]["memory"].get("restored_nodes", 0)
                        for q in teachers["queries"]
                        if q["arm"] == arm
                    )
                    for arm in ARMS
                },
            )
        fit_paths = sorted((OUT / "models" / lane).glob("*/*.fit.json"))
        fits = [read(p) for p in fit_paths]
        if fits:
            item["fits"] = dict(
                count=len(fits),
                distinct_final_bytes=len({r["final_sha256"] for r in fits}),
                all_actual_updates_48=all(r["updates"] == 48 for r in fits),
                changed_from_init=sum(not r["model_alias_init"] for r in fits),
                total_train_cpu_ns=sum(r["train_cpu_ns"] for r in fits),
                parameter_delta_l2=[r["parameter_delta_l2"] for r in fits],
            )
        epoch = OUT / "epochs" / (lane + ".json")
        if epoch.exists():
            item["epoch"] = read(epoch)["status"]
        summary["lanes"][lane] = item
    for kind in ("weight", "search"):
        games = [read(p) for p in sorted((OUT / "games" / kind).glob("*.json"))]
        counts = collections.Counter(g["status"] for g in games)
        eligible = [g for g in games if g["strength_credit_eligible"]]
        completed = [g for g in eligible if g["status"] == "completed"]
        wins = sum(g["candidate_outcome"] == 1 for g in completed)
        losses = sum(g["candidate_outcome"] == -1 for g in completed)
        draws = sum(g["candidate_outcome"] == 0 for g in completed)
        unresolved = len(eligible) - len(completed)
        raw_completed = [g for g in games if g["status"] == "completed"]
        raw_outcomes = dict(
            wins=sum(g["candidate_outcome"] == 1 for g in raw_completed),
            losses=sum(g["candidate_outcome"] == -1 for g in raw_completed),
            native_draws=sum(g["candidate_outcome"] == 0 for g in raw_completed),
            unresolved=len(games) - len(raw_completed),
        )
        transcript_groups = collections.Counter(
            objsha(
                {
                    "lane": g["spec"]["lane"],
                    "config": g["spec"]["opening"]["state"]["config"],
                    "opening_history": g["spec"]["opening"]["history"],
                    "full_history": g["spec"]["opening"]["history"]
                    + [m["chosen"]["move_id"] for m in g["moves"]],
                    "model_sha256_by_side": g["model_sha256_by_side"],
                    "candidate_player": g["spec"]["candidate_player"],
                }
            )
            for g in games
        )
        summary["games"][kind] = dict(
            total=len(games),
            status_counts=dict(counts),
            raw_outcomes=raw_outcomes,
            strength_eligible_games=len(eligible),
            null_model_alias_control_games=len(games) - len(eligible),
            candidate_wins=wins,
            candidate_losses=losses,
            native_draws=draws,
            unresolved=unresolved,
            score_completed=(wins + 0.5 * draws) / len(completed)
            if completed
            else None,
            score_all_lower=(wins + 0.5 * draws) / len(eligible) if eligible else None,
            score_all_upper=(wins + 0.5 * draws + unresolved) / len(eligible)
            if eligible
            else None,
            full_game_identity_group_sizes=sorted(
                transcript_groups.values(), reverse=True
            ),
            overlap_games=sum(bool(g["overlap_encounters"]) for g in games),
            native_cpu_ns=sum(g["native_process"]["cpu_ns"] for g in games),
            wall_ns=sum(g["complete_game_wall_ns"] for g in games),
            physical_evaluator_calls_known=sum(
                g["answered_physical_evaluator_calls"] for g in games
            ),
            unknown_evaluator_count_games=sum(
                g["physical_evaluator_calls_unknown"] for g in games
            ),
        )
    summary["totals"] = dict(
        teacher_queries=sum(
            x.get("teachers", {}).get("queries", 0) for x in summary["lanes"].values()
        ),
        fits=sum(x.get("fits", {}).get("count", 0) for x in summary["lanes"].values()),
        epoch_verified=sum(
            x.get("epoch") == "implementation_verified"
            for x in summary["lanes"].values()
        ),
    )
    save(OUT / "LEARNING152.json", summary)
    lines = [
        "# Origin152 fresh native learning and play",
        "",
        "Status and measured outcomes below refer to completed saved receipts. Unresolved games retain null outcomes.",
        "",
        f"Teacher queries: {summary['totals']['teacher_queries']}/2208. Actual fits: {summary['totals']['fits']}/92. Verified actual-fit epoch fixtures: {summary['totals']['epoch_verified']}/23.",
        "",
        "| Contrast | Saved games | Eligible | Alias controls | Wins | Losses | Native draws | Eligible unresolved |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind, row in summary["games"].items():
        lines.append(
            f"| {kind} | {row['total']} | {row['strength_eligible_games']} | {row['null_model_alias_control_games']} | {row['candidate_wins']} | {row['candidate_losses']} | {row['native_draws']} | {row['unresolved']} |"
        )
    lines += [
        "",
        "The weight contrast uses baseline search for both newly fitted students. The search contrast uses the same frozen B1507 weights on both sides.",
        "Teacher values at nonterminal states are bootstrap targets. Byte-identical B/M student pairs are null controls excluded from every strength score; raw outcomes remain separately recorded. Input overlap is retained in the JSON evidence.",
        "Color swaps and initialization repeats share opening families. Raw game counts are not independent opening counts.",
        "Complete source requests/responses, fitted model bytes, per-fit actual-gradient receipts and full game trajectories are preserved beside this summary.",
    ]
    (OUT / "SUMMARY152.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary["totals"]), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=("panel", "teachers", "fit", "games", "summarize", "all")
    )
    parser.add_argument("--lanes", default="")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--game-kind", choices=("all", "weight", "search"), default="all"
    )
    args = parser.parse_args()
    selected = args.lanes.split(",") if args.lanes else lanes()
    if (
        not selected
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(lanes())
    ):
        raise ContractError("invalid selected lanes")
    if args.stage == "summarize":
        summarize()
        return
    ensure_plan()
    if args.stage in ("panel", "all"):
        run_panel(selected)
    if args.stage in ("teachers", "all"):
        parallel_jobs(teacher_lane, selected, "teachers", args.workers)
    if args.stage in ("fit", "all"):
        parallel_jobs(fit_lane, selected, "fit", args.workers)
    if args.stage in ("games", "all"):
        results = parallel_jobs(
            game_one,
            game_specs(selected, args.game_kind),
            "games_" + args.game_kind,
            args.workers,
        )
        if any(r["status"] == "error" for r in results):
            raise ContractError(
                "native game errors preserved; inspect before admitting results"
            )
    summarize()


if __name__ == "__main__":
    main()
