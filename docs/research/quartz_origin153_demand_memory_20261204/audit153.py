#!/usr/bin/env python3
"""Independent Origin153 raw reconciliation; never runs experiments.

Only Python's standard library is used. Drivers, their analyzers and model
inference code are not imported. Experimental inputs are opened read-only.
The report is created exclusively: a previous report is never overwritten.
Missing planned artifacts are BLOCKED, contradictory evidence is FAIL, and
PASS_SCOPED means complete reconciliation, never algorithmic improvement.
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import traceback

ARMS = {"F": "fresh153", "L": "lazy153", "P": "physical153", "R": "reinvest153"}
SEMANTICS = {
    "fresh153": "fresh153_history_exact_logical",
    "lazy153": "lazy153_demand_reconstruction_logical",
    "physical153": "physical153_root_inclusive_cap",
    "reinvest153": "reinvest153_demand_reconstruction_physical",
}
SEEDS = (1535101, 1535103)
CONTEXTS = ("repeat_root", "forward_descendant", "trained_epoch", "repeat8")
CAPS = (16, 32, 64)
FAMILIES = ("chess", "connect4", "go", "gomoku", "hex", "tictactoe")
LANES = {
    "tictactoe",
    "gomoku7",
    "gomoku9",
    "gravity_connect4",
    "hex5",
    "chess",
    "chess960",
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "gomoku15_free",
    "gomoku15_std",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_caro",
    "rapfi15",
}
EXTERNAL_ROUTES = {
    ("core", "tictactoe", "OpenSpiel"),
    ("core", "chess", "Stockfish"),
    ("core", "chess960", "Stockfish"),
    ("core", "gravity_connect4", "Pons"),
    ("core", "hex5", "MoHex"),
    *(
        ("core", x, "GNU Go")
        for x in (
            "go5_cn",
            "go9_cn",
            "go9_jp",
            "go13_cn",
            "go13_jp",
            "go19_cn",
            "go19_jp",
        )
    ),
    *(
        ("core", x, "Rapfi")
        for x in (
            "gomoku9",
            "gomoku15_free",
            "gomoku15_std",
            "gomoku15_renju",
            "rapfi15",
        )
    ),
    ("specialist", "gomoku7", "NN7_X1_policy"),
    ("specialist", "rapfi15", "Rapfi_NNUE_policy"),
}
SPAWNED = {
    "Stockfish",
    "GNU Go",
    "MoHex",
    "Rapfi",
    "NN7_X1_policy",
    "Rapfi_NNUE_policy",
}
EXT_SCORED = {
    "TERMINAL_NATIVE",
    "TERMINAL_NATIVE_AND_OPENSPIEL",
    "TERMINAL_GNU_ADJUDICATED",
    "EXTERNAL_RESIGNATION",
}
EXT_UNSCORED = {
    "BLOCKED_MODEL",
    "BLOCKED_ROUTE",
    "CENSORED_PLY",
    "CENSORED_WALL",
    "NATIVE_JAPANESE_CYCLE_VOID",
    "RULE_INCOMPATIBLE",
    "EXECUTION_FAILED",
}


class EvidenceError(Exception):
    pass


class MissingEvidence(Exception):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def integer(value, name, minimum=0):
    require(
        type(value) is int and value >= minimum, f"{name}: invalid integer {value!r}"
    )
    return value


def number(value, name, minimum=None):
    require(
        type(value) in (int, float) and math.isfinite(value),
        f"{name}: invalid finite number",
    )
    if minimum is not None:
        require(value >= minimum, f"{name}: below {minimum}")
    return value


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def objsha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def science_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, ("origin153",) + parts)).encode()).digest()[
            :8
        ],
        "big",
    )


def close(left, right, where="value"):
    """Exact structure/integers; only finite floating arithmetic gets tolerance."""
    if isinstance(left, dict) and isinstance(right, dict):
        require(set(left) == set(right), f"{where}: dictionary keys differ")
        for key in left:
            close(left[key], right[key], f"{where}/{key}")
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        require(len(left) == len(right), f"{where}: list length differs")
        for i, (a, b) in enumerate(zip(left, right)):
            close(a, b, f"{where}/{i}")
    elif type(left) in (int, float) and type(right) in (int, float):
        number(left, where)
        number(right, where)
        if type(left) is int and type(right) is int:
            require(left == right, f"{where}: integer mismatch {left} != {right}")
        else:
            require(
                math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12),
                f"{where}: numerical mismatch {left} != {right}",
            )
    else:
        require(
            type(left) is type(right) and left == right, f"{where}: value/type mismatch"
        )


def family(lane):
    if lane.startswith("chess"):
        return "chess"
    if lane.startswith("gomoku") or lane == "rapfi15":
        return "gomoku"
    if lane.startswith("go"):
        return "go"
    return {"tictactoe": "tictactoe", "gravity_connect4": "connect4", "hex5": "hex"}[
        lane
    ]


def bounds(rows, key="candidate_outcome"):
    n = len(rows)
    values = [row.get(key) for row in rows]
    require(
        all(v is None or type(v) in (int, float) and v in (-1, 0, 1) for v in values),
        "invalid outcome in completion bounds",
    )
    w, d, l = (sum(v == k for v in values) for k in (1, 0, -1))
    unknown = n - w - d - l
    interval = [(w - l - unknown) / n, (w - l + unknown) / n] if n else [-1.0, 1.0]
    return dict(N=n, W=w, D=d, L=l, unknown=unknown, bounds=interval)


def native_signature(search):
    return objsha({k: v for k, v in search.items() if k != "client_model_identity"})


def validate_search(r, arm, cap, model, state=None):
    require(arm in SEMANTICS, "unknown153 arm")
    require(
        r.get("arm") == arm and r.get("arm_semantics") == SEMANTICS[arm], "arm identity"
    )
    require(r.get("requested_iters") == cap, "requested budget differs")
    n = integer(r["iterations"], "iterations")
    p = integer(r["evaluator_calls"], "physical calls")
    root = integer(r["root_evaluator_calls"], "root calls")
    leaf = integer(r["iteration_evaluator_calls"], "iteration calls")
    for k, expected in (
        ("physical_budget_used", p),
        ("work_tokens_used", n),
        ("root_visits", n),
        ("root_visits_delta", n),
        ("revalidation_forwards", 0),
    ):
        require(integer(r[k], k) == expected, f"{k}: accounting mismatch")
    require(
        root <= 1 and root + leaf == p and leaf <= n,
        "root-inclusive evaluator accounting",
    )
    terminal = r.get("stop_reason") == "native_terminal"
    if state is not None:
        require(terminal == state["terminal"], "terminal flag/stop mismatch")
    paid = arm in ("physical153", "reinvest153")
    require(r.get("physical_cap") == (cap if paid else None), "physical cap contract")
    require(
        r.get("logical_limit") == cap * (2 if paid else 1), "logical limit contract"
    )
    require(
        n <= cap * (2 if paid else 1) and p <= (cap if paid else cap + 1),
        "budget exceeded",
    )
    if terminal:
        require(n == p == root == leaf == 0, "terminal work must be zero")
        require(
            r.get("chosen") is None and r.get("policy") == [], "terminal policy/chosen"
        )
    elif paid:
        reason = "physical_evaluator_cap" if p == cap else "logical_safety_cap"
        require(r.get("stop_reason") == reason, "physical stop reason")
        require(p == cap or n == 2 * cap, "underfilled physical/logical budget")
    else:
        require(
            n == cap and r.get("stop_reason") == "logical_iteration_cap",
            "fixed logical stop",
        )
    require(r.get("n_actions") == model["n_actions"], "action dimension")
    if not terminal:
        require(
            r.get("model_bytes") == model["bytes"]
            and r.get("model_digest") == model["native_digest"]
            and r.get("model_digest_kind") == "fnv1a64_noncryptographic_bytes_index",
            "loaded model identity",
        )
        if "model_path" in r:
            require(
                Path(r["model_path"]).resolve() == Path(model["path"]).resolve(),
                "loaded model path",
            )
        require(isinstance(r.get("chosen"), dict), "missing nonterminal chosen move")
        policy = r.get("policy")
        require(isinstance(policy, list) and policy, "missing nonterminal policy")
        require(
            sum(integer(x["visits"], "policy visits") for x in policy) == n,
            "policy visit sum",
        )
        require(
            abs(sum(number(x["prob"], "policy prob", 0) for x in policy) - 1) <= 2e-5,
            "policy mass",
        )
        require(
            len({x["move_id"] for x in policy}) == len(policy), "duplicate policy move"
        )
        if state is not None:
            legal = {m["move_id"]: m for m in state["legal"]}
            require(
                set(legal) == {x["move_id"] for x in policy},
                "incomplete typed legal support",
            )
            require(
                all(
                    x["policy_idx"] == legal[x["move_id"]]["policy_idx"] for x in policy
                ),
                "policy action alias mismatch",
            )
            require(
                r["chosen"] == legal.get(r["chosen"].get("move_id")),
                "chosen typed descriptor",
            )
    number(r["root_value"], "root value")
    memory = r["memory"]
    for key in (
        "initial_live_visits",
        "initial_live_w",
        "initial_live_m2",
        "historical_visits_imported",
        "stale_evaluator_hits",
    ):
        require(memory.get(key) == 0, f"freshness/epoch invariant {key}")
    if "store_records" in memory:
        require(
            memory["stm_records"] + memory["ltm_records"] == memory["store_records"],
            "tier sum",
        )
        for count, limit in (
            ("store_records", "max_records"),
            ("stm_records", "max_stm_records"),
            ("ltm_records", "max_ltm_records"),
            ("store_charged_bytes", "max_store_bytes"),
        ):
            require(
                integer(memory[count], count) <= integer(memory[limit], limit),
                f"memory limit {count}",
            )


class Audit:
    def __init__(self, docs, run):
        self.d = docs.resolve()
        self.root = self.d.parents[2]
        self.run = run.resolve()
        self.learn = self.run / "learning153"
        self.ext = self.run / "external153"
        self.files = {}
        self.model_cache = {}
        self.missing = []
        self.failures = []
        self.sections = {}
        self.inputs = {}
        self.plan = None
        self.panel = None
        self.cost = {}
        self.fits = {}
        self.games = []
        self.external = []
        self.rep_cost = {}
        self.raw_catalog = {}
        self.cost_start_times = {}
        self.search_count = 0
        self.teacher_logs = 0
        self.cost_logs = 0

    def sha(self, path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(str(path))
        st = path.stat()
        ident = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        old = self.files.get(str(path))
        if old is not None:
            require(tuple(old["stat"]) == ident, f"input changed during audit: {path}")
            return old["sha256"]
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        st2 = path.stat()
        require(
            ident
            == (st2.st_dev, st2.st_ino, st2.st_size, st2.st_mtime_ns, st2.st_ctime_ns),
            f"input changed while hashing: {path}",
        )
        self.files[str(path)] = dict(sha256=h.hexdigest(), bytes=st.st_size, stat=ident)
        return h.hexdigest()

    def read(self, path):
        self.sha(path)
        return json.loads(
            Path(path).read_text(),
            parse_constant=lambda s: (_ for _ in ()).throw(
                EvidenceError("nonfinite JSON token " + s)
            ),
        )

    def model(self, path):
        path = Path(path).resolve()
        digest = self.sha(path)
        key = (str(path), digest)
        if key not in self.model_cache:
            raw = path.read_bytes()
            require(raw[:8] == b"QZ139MLP" and len(raw) >= 20, "SmallNet header")
            dim, hidden, actions = struct.unpack("<III", raw[8:20])
            require((dim, hidden) == (256, 32), "SmallNet shape")
            require(
                len(raw)
                == 20
                + 4 * (dim * hidden + hidden + hidden * actions + actions + hidden + 1),
                "SmallNet byte count",
            )
            require(
                all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", raw[20:])),
                "nonfinite model weight",
            )
            f = 0xCBF29CE484222325
            for b in raw:
                f = ((f ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
            self.model_cache[key] = dict(
                path=str(path),
                sha256=digest,
                bytes=len(raw),
                native_digest=f"{f:016x}",
                n_actions=actions,
            )
        return self.model_cache[key]

    def attempt(self, label, func):
        try:
            return func()
        except FileNotFoundError as error:
            self.missing.append(dict(scope=label, path=str(error)))
        except MissingEvidence as error:
            self.missing.append(dict(scope=label, prerequisite=str(error)))
        except Exception as error:
            self.failures.append(
                dict(
                    scope=label,
                    error=repr(error),
                    traceback=traceback.format_exc(limit=4),
                )
            )
        return None

    def section(self, name, func):
        before = (len(self.missing), len(self.failures))
        value = self.attempt(name, func)
        status = (
            "FAIL"
            if len(self.failures) > before[1]
            else "BLOCKED"
            if len(self.missing) > before[0]
            else "RECONCILED"
        )
        self.sections[name] = dict(status=status, result=value)
        print(
            json.dumps(dict(audit_section=name, status=status), ensure_ascii=False),
            flush=True,
        )

    def model_path(self, lane, seed, arm):
        return self.learn / "models" / lane / str(seed) / (arm + ".bin")

    def roots(self, lane, split):
        return self.panel["lanes"][lane]["splits"][split]

    def binding(self, row):
        require(row.get("plan_sha256") == self.plan_sha, "science plan binding")

    def process(self, life, clean=True):
        integer(life["cpu_ns"], "child CPU")
        require(
            life["cpu_ns"] == round((life["user_cpu_s"] + life["system_cpu_s"]) * 1e9),
            "wait4 CPU arithmetic",
        )
        integer(life["wall_ns"], "child wall")
        if clean:
            require(life.get("exit_code") == 0, "native process did not exit cleanly")

    def native_log(self, path, expected_count=None, allow_failure=False):
        """Stream the original line protocol, including omitted warmups/errors."""
        self.sha(path)
        state = None
        pending = None
        signatures = []
        known = unknown = spawns = 0
        exits = []
        failed = []
        requests = []
        spawn_times = []
        with Path(path).open() as stream:
            for line_no, line in enumerate(stream, 1):
                event = json.loads(line)
                kind = event.get("event")
                if kind == "spawn":
                    spawns += 1
                    state = None
                    pending = None
                    spawn_times.append(event.get("utc"))
                    require(
                        Path(event["binary"]).resolve()
                        == (self.run / "mcts_demo153").resolve(),
                        "log binary path",
                    )
                elif kind == "request":
                    require(
                        pending is None, f"overlapping native request line {line_no}"
                    )
                    pending = event["request"]
                elif kind == "response":
                    request, response = event["request"], event["response"]
                    require(pending == request, "native request/response pairing")
                    pending = None
                    if request["cmd"] == "search":
                        search = response.get("search")
                        value = (
                            search.get("evaluator_calls")
                            if isinstance(search, dict)
                            else None
                        )
                        if type(value) is int and value >= 0:
                            known += value
                        else:
                            unknown += 1
                        if response.get("ok"):
                            require(state is not None, "search before open")
                            for key in (
                                "config",
                                "history",
                                "current_player",
                                "terminal",
                                "legal",
                                "encoder_revision",
                            ):
                                require(
                                    response.get(key) == state.get(key),
                                    "search changed native state: " + key,
                                )
                            model = self.model(request["model_path"])
                            validate_search(
                                search, request["arm"], request["iters"], model, state
                            )
                            signatures.append(native_signature(search))
                            self.search_count += 1
                            requests.append(
                                dict(
                                    arm=request["arm"],
                                    cap=request["iters"],
                                    model=str(Path(request["model_path"]).resolve()),
                                    history=state["history"],
                                    seed=request["seed"],
                                )
                            )
                    if not response.get("ok"):
                        failed.append(
                            dict(
                                line=line_no,
                                request=request,
                                error=response.get("error"),
                            )
                        )
                    elif request["cmd"] in ("open", "step", "inspect"):
                        if request["cmd"] == "step":
                            require(
                                state is not None
                                and response["history"][:-1] == state["history"],
                                "step history prefix",
                            )
                            require(
                                response["history"][-1] == request["action"]["move_id"],
                                "step action/history",
                            )
                        state = response
                    elif request["cmd"] == "close":
                        state = None
                elif kind == "exit":
                    exits.append(event)
        require(spawns == len(exits) and spawns >= 1, "unclosed native process in log")
        if not allow_failure:
            require(
                not failed and all(e["exit_code"] == 0 for e in exits),
                "failed native log process/response",
            )
            require(pending is None, "unanswered native request")
        if expected_count is not None:
            require(
                len(signatures) == expected_count,
                f"native search count {len(signatures)} != {expected_count}",
            )
        inflight = pending is not None and pending.get("cmd") == "search"
        return dict(
            signatures=signatures,
            requests=requests,
            known=known,
            unknown=unknown,
            inflight=inflight,
            exits=exits,
            spawns=spawns,
            failures=failed,
            spawn_times=spawn_times,
        )

    def plan_section(self):
        self.plan = self.read(self.d / "PLAN153.json")
        self.plan_sha = self.sha(self.d / "PLAN153.json")
        p = self.plan
        require(p["schema"] == "origin153_frozen_plan/v1", "plan schema")
        require(set(p["lanes"]) == LANES and len(p["lanes"]) == 23, "23-lane contract")
        self.lanes = p["lanes"]
        close(p["arms"], ARMS, "arms")
        close(p["seeds"], list(SEEDS), "seeds")
        close(p["cost_contexts"], list(CONTEXTS))
        close(p["cost_caps"], list(CAPS))
        require(
            p["cost_cells"] == 1104
            and p["native_game_counts"] == {"weight": 184, "search": 92},
            "plan cell counts",
        )
        for field, expected in (
            ("train_roots", 32),
            ("teacher_cap", 32),
            ("warmups", 2),
            ("reference_roots", 16),
            ("reference_cap", 128),
            ("reference_warmups", 0),
            ("fits", 184),
            ("updates", 48),
            ("lr", 0.08),
        ):
            require(p["training"][field] == expected, "training contract " + field)
        helper = (
            self.root
            / "docs/research/quartz_origin152_adaptive_memory_20261204/learning152.py"
        )
        for key, path in (
            ("binary_sha256", self.run / "mcts_demo153"),
            ("driver_sha256", self.d / "research153.py"),
            ("helper_sha256", helper),
            ("contract_sha256", self.d / "EXECUTION_CONTRACT153.json"),
            ("panel_sha256", self.learn / "PANEL153.json"),
            ("scoring_sha256", self.d / "NUMERICS153.md"),
        ):
            require(p[key] == self.sha(path), "plan source hash " + key)
        release = self.read(self.d / "RELEASE153.json")
        require(
            release.get("scientific_data") is True
            and release["binary_sha256"] == p["binary_sha256"],
            "C06 release identity",
        )
        for head in (p["source_commit"], release["code_head"]):
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", head, "HEAD"],
                cwd=self.root,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        self.panel = self.read(self.learn / "PANEL153.json")
        require(
            self.sha(p["panel_source"]) == p["panel_sha256"],
            "parent panel exact identity",
        )
        require("not blind" in p["panel_exposure"], "known panel exposure missing")
        require(set(self.panel["lanes"]) == LANES, "panel lane set")
        for lane in self.lanes:
            for split, count in (
                ("train", 32),
                ("calibration", 8),
                ("test", 8),
                ("play", 2),
            ):
                rows = self.roots(lane, split)
                require(
                    len(rows) == count and len({r["id"] for r in rows}) == count,
                    "panel split count/IDs",
                )
                require(
                    all(not r["state"]["terminal"] for r in rows), "terminal panel root"
                )
            ident = self.model(self.run / "frozen_models" / (lane + ".bin"))
            require(
                ident["sha256"]
                == p["frozen_models"][lane]["sha256"]
                == self.sha(p["frozen_models"][lane]["source"]),
                "frozen teacher bytes",
            )
        return dict(
            lanes=23,
            plan_sha256=self.plan_sha,
            binary_sha256=p["binary_sha256"],
            panel_sha256=p["panel_sha256"],
            panel_exposure=p["panel_exposure"],
        )

    def teacher_one(self, lane):
        row = self.read(self.learn / "teachers" / (lane + ".json"))
        self.binding(row)
        model = self.model(self.run / "frozen_models" / (lane + ".bin"))
        close(row["teacher_model"], model, "teacher model")
        require(
            row["lane"] == lane and len(row["queries"]) == 144,
            "teacher query count/identity",
        )
        require(
            row["warmups_per_root"] == 2 and row["warmup_cost_included"] is True,
            "warmup declaration",
        )
        expected = {
            (r["id"], label) for r in self.roots(lane, "train") for label in ARMS
        }
        expected |= {
            (r["id"], "reference")
            for split in ("calibration", "test")
            for r in self.roots(lane, split)
        }
        index = {(q["root_id"], q["arm"]): q for q in row["queries"]}
        require(
            len(index) == 144 and set(index) == expected, "teacher query identities"
        )
        rootmap = {
            r["id"]: (split, r)
            for split in ("train", "calibration", "test")
            for r in self.roots(lane, split)
        }
        for q in row["queries"]:
            split, root = rootmap[q["root_id"]]
            require(q["split"] == split, "teacher split")
            arm = "fresh153" if q["arm"] == "reference" else ARMS[q["arm"]]
            validate_search(
                q["search"],
                arm,
                128 if q["arm"] == "reference" else 32,
                model,
                root["state"],
            )
            t = q["target"]
            state = root["state"]
            require(
                t["x"] == state["x256"] and t["typed_legal"] == state["legal"],
                "teacher inputs",
            )
            require(
                t["legal"] == [m["policy_idx"] for m in state["legal"]],
                "teacher policy indices",
            )
            policies = {m["move_id"]: m for m in q["search"]["policy"]}
            counts = [policies[m["move_id"]]["visits"] for m in state["legal"]]
            require(
                t["fresh_visits"] == counts and t["fresh_visits_total"] == sum(counts),
                "teacher fresh count",
            )
            close(
                t["policy"],
                [n / sum(counts) for n in counts]
                if sum(counts)
                else [policies[m["move_id"]]["prob"] for m in state["legal"]],
                "teacher target",
            )
            require(
                t["value"] == q["search"]["root_value"] and t["weight"] == 1,
                "teacher value/weight",
            )
        for r in self.roots(lane, "train"):
            require(
                index[r["id"], "F"]["target"] == index[r["id"], "L"]["target"],
                "F/L teacher null",
            )
        require(row["fixed_logical_equal_pairs"] == 32, "F/L teacher pair count")
        for label, arm in ARMS.items():
            log = self.native_log(
                self.learn / "logs/teachers" / f"{lane}-{label}.jsonl", 96
            )
            require(
                log["spawns"] == 1, "teacher attempt history outside reported lifetime"
            )
            for i, root in enumerate(self.roots(lane, "train")):
                q = index[root["id"], label]
                require(
                    log["signatures"][3 * i + 2] == native_signature(q["search"]),
                    "teacher final query/raw log",
                )
                for req in log["requests"][3 * i : 3 * i + 3]:
                    require(
                        req["arm"] == arm
                        and req["cap"] == 32
                        and req["history"] == root["history"]
                        and req["seed"] == science_seed("teacher", lane, root["id"])
                        and req["model"] == model["path"],
                        "teacher warmup actual request",
                    )
            life = row["lifetimes"][label]
            self.process(life)
            require(
                life["cpu_ns"] == log["exits"][0]["cpu_ns"],
                "teacher process receipt/log CPU",
            )
            require(
                life["allin_cpu_ns"] == life["cpu_ns"] + life["client_cpu_ns"],
                "teacher CPU arithmetic",
            )
            self.teacher_logs += 96
        reference = self.native_log(
            self.learn / "logs/teachers" / f"{lane}-reference.jsonl", 16
        )
        order = [
            r for split in ("calibration", "test") for r in self.roots(lane, split)
        ]
        require(
            reference["signatures"]
            == [native_signature(index[r["id"], "reference"]["search"]) for r in order],
            "common reference/raw logs",
        )
        require(
            all(
                r["arm"] == "fresh153" and r["cap"] == 128
                for r in reference["requests"]
            ),
            "common high-budget reference",
        )
        require(
            all(
                req["history"] == root["history"]
                and req["seed"] == science_seed("reference", lane, root["id"])
                for req, root in zip(reference["requests"], order)
            ),
            "reference root/seed identity",
        )
        life = row["reference_lifetime"]
        self.process(life)
        require(
            reference["spawns"] == 1
            and life["cpu_ns"] == reference["exits"][0]["cpu_ns"],
            "reference process ledger",
        )
        require(
            life["allin_cpu_ns"] == life["cpu_ns"] + life["client_cpu_ns"],
            "reference CPU sum",
        )
        require(
            row["generation_allin_cpu_ns"]
            == row["complete_client_cpu_ns"]
            + life["cpu_ns"]
            + sum(v["cpu_ns"] for v in row["lifetimes"].values()),
            "complete teacher lifecycle CPU",
        )
        self.teacher_logs += 16
        return row

    def teachers_section(self):
        rows = [
            self.attempt("teacher/" + lane, lambda lane=lane: self.teacher_one(lane))
            for lane in self.lanes
        ]
        if any(r is None for r in rows):
            raise MissingEvidence("complete valid teacher evidence is unavailable")
        require(self.teacher_logs == 9200, "actual teacher/warmup/reference searches")
        return dict(
            lanes=23,
            target_queries=3312,
            actual_native_search_requests=9200,
            F_L_equal_teacher_pairs=736,
            allin_cpu_ns=sum(r["generation_allin_cpu_ns"] for r in rows),
        )

    def fit_one(self, lane, seed, label):
        path = self.model_path(lane, seed, label)
        row = self.read(path.with_suffix(".fit.json"))
        self.binding(row)
        ident = self.model(path)
        initial = self.model(self.model_path(lane, seed, "init"))
        require(
            (row["lane"], row["seed"], row["arm"], row["status"])
            == (lane, seed, label, "completed"),
            "fit identity/status",
        )
        require(
            row["model_path"] == str(path) and row["final_sha256"] == ident["sha256"],
            "final model bytes",
        )
        require(
            row["initial_sha256"] == initial["sha256"] != ident["sha256"],
            "initial/updated model bytes",
        )
        require(
            row["teacher_sha256"]
            == self.sha(self.learn / "teachers" / (lane + ".json")),
            "actual teacher binding",
        )
        for key in ("steps", "updates", "backward_passes", "optimizer_updates"):
            require(integer(row[key], key) == 48, "actual fit update total " + key)
        require(
            row["optimizer"] == "torch.optim.SGD"
            and row["lr"] == 0.08
            and row["threads"] == 1,
            "optimizer contract",
        )
        require(
            row["selection"] == "fixed_final_update"
            and row["training_update_forward_rows"] == 48 * 32,
            "fit selection/rows",
        )
        require(
            integer(row["changed_parameters"], "changed parameters") > 0
            and row["parameter_delta_l2"] > 0,
            "no actual parameter update",
        )
        old_weights = struct.iter_unpack("<f", Path(initial["path"]).read_bytes()[20:])
        new_weights = struct.iter_unpack("<f", path.read_bytes()[20:])
        actual_changed = sum(a[0] != b[0] for a, b in zip(old_weights, new_weights))
        require(
            actual_changed == row["changed_parameters"],
            "changed-parameter count disagrees with actual float32 weights",
        )
        require(len(row["step_receipts"]) == 48, "missing optimizer step evidence")
        for i, step in enumerate(row["step_receipts"], 1):
            require(
                step["step"] == i
                and step["optimizer_updates"] == step["backward_passes"] == 1,
                "optimizer step sequence",
            )
            number(step["objective"], "objective")
            number(step["gradient_l2"], "gradient norm", 0)
            integer(step["cpu_ns"], "step CPU")
        require(
            [r["step"] for r in row["curve"]] == [0, 8, 16, 24, 32, 40, 48],
            "fixed training curve",
        )
        for split in ("calibration", "test"):
            for field in ("heldout_reference", "initial_heldout_reference"):
                for value in row[field][split].values():
                    number(value, "heldout metric")
        inf = row["inference"]
        require(
            inf["absolute_tolerance"] == 2e-5
            and 0 <= inf["policy_max_abs_error"] <= 2e-5
            and 0 <= inf["value_abs_error"] <= 2e-5,
            "inference parity",
        )
        self.fits[lane, seed, label] = row
        self.raw_catalog[f"fit:{lane}:{seed}:{label}"] = path.with_suffix(".fit.json")
        self.raw_catalog[f"fit/{lane}/{seed}/{label}"] = path.with_suffix(".fit.json")
        self.raw_catalog[f"model:{lane}:{seed}:{label}"] = path
        return row

    def fits_section(self):
        for lane in self.lanes:
            for seed in SEEDS:
                for label in ARMS:
                    self.attempt(
                        f"fit/{lane}/{seed}/{label}",
                        lambda lane=lane, seed=seed, label=label: self.fit_one(
                            lane, seed, label
                        ),
                    )
        if len(self.fits) != 184:
            raise MissingEvidence("all 184 independently reconciled fits are required")
        aliases = 0
        attempts_total = 0
        cpu_total = 0
        for lane in self.lanes:
            aggregate = self.read(self.learn / "fits" / (lane + ".json"))
            self.binding(aggregate)
            expected = [
                self.fits[lane, seed, label] for seed in SEEDS for label in ARMS
            ]
            require(aggregate["fits"] == expected, "fit aggregate/raw receipt mismatch")
            pr = []
            for seed in SEEDS:
                require(
                    self.model(self.model_path(lane, seed, "F"))["sha256"]
                    == self.model(self.model_path(lane, seed, "L"))["sha256"],
                    "F/L optimizer byte null",
                )
                if (
                    self.fits[lane, seed, "P"]["final_sha256"]
                    == self.fits[lane, seed, "R"]["final_sha256"]
                ):
                    aliases += 1
                    pr.append(seed)
            require(
                aggregate["FL_byte_equal_seeds"] == list(SEEDS)
                and aggregate["PR_alias_seeds"] == pr,
                "alias declarations",
            )
            attempt_paths = sorted((self.learn / "fit_attempts" / lane).glob("*.json"))
            require(attempt_paths, "missing complete fit attempt ledger")
            attempts = [self.read(p) for p in attempt_paths]
            require(
                sorted(map(objsha, attempts))
                == sorted(map(objsha, aggregate["complete_cost_attempts"])),
                "all fit attempts must remain included",
            )
            for attempt in attempts:
                self.binding(attempt)
                self.process(attempt["native_inference_epoch_process"])
                require(
                    attempt["allin_cpu_ns"]
                    == attempt["client_cpu_ns"]
                    + attempt["native_inference_epoch_process"]["cpu_ns"],
                    "fit lifecycle CPU",
                )
            require(
                aggregate["allin_cpu_ns_total_attempts"]
                == sum(a["allin_cpu_ns"] for a in attempts),
                "fit attempts total",
            )
            log = self.native_log(self.learn / "logs/inference" / (lane + ".jsonl"))
            require(log["spawns"] == len(attempts), "fit log/attempt count")
            require(
                sorted(e["cpu_ns"] for e in log["exits"])
                == sorted(
                    a["native_inference_epoch_process"]["cpu_ns"] for a in attempts
                ),
                "fit process CPU/log reconciliation",
            )
            observed_models = {
                r["model"]
                for r in log["requests"]
                if r["arm"] == "fresh153" and r["cap"] == 1
            }
            require(
                all(
                    str(self.model_path(lane, seed, label)) in observed_models
                    for seed in SEEDS
                    for label in ARMS
                ),
                "actual fitted native inference missing",
            )
            epoch = self.read(self.learn / "epochs" / (lane + ".json"))
            self.binding(epoch)
            require(
                epoch["actual_fit_updates"] == 48
                and epoch["status"] == "implementation_verified",
                "epoch fixture",
            )
            before, after = epoch["before"], epoch["after"]
            validate_search(
                before,
                "lazy153",
                16,
                self.model(self.model_path(lane, SEEDS[0], "init")),
            )
            validate_search(
                after, "lazy153", 16, self.model(self.model_path(lane, SEEDS[0], "R"))
            )
            require(
                before["model_digest"] != after["model_digest"]
                and after["root_evaluator_calls"] == 1,
                "changed epoch must pay current forward",
            )
            require(
                native_signature(before) in log["signatures"]
                and native_signature(after) in log["signatures"],
                "epoch raw query evidence",
            )
            attempts_total += len(attempts)
            cpu_total += aggregate["allin_cpu_ns_total_attempts"]
        return dict(
            fits=184,
            optimizer_updates=8832,
            F_L_byte_equal_pairs=46,
            P_R_alias_pairs=aliases,
            retained_fit_attempts=attempts_total,
            allin_cpu_ns=cpu_total,
        )

    def cost_one(self, lane, ctx, cap, label, rep=0):
        canonical_id = f"{lane}-{ctx}-{cap}-{label}"
        ident = f"rep{rep}--{canonical_id}" if rep else canonical_id
        path = self.run / "cost153" / (ident + ".json")
        row = self.read(path)
        expected_cell = dict(lane=lane, context=ctx, cap=cap, arm=label, id=ident)
        if rep:
            expected_cell.update(
                canonical_id=canonical_id,
                measurement_replication=rep,
                replication_plan_sha256=self.sha(self.d / "REPRO_PLAN153.json"),
            )
        require(row["cell"] == expected_cell, "cost cell identity")
        self.binding(row)
        require(row["binary_sha256"] == self.plan["binary_sha256"], "cost binary")
        require(
            row["status"] == "completed" and row["failure"] is None,
            "failed cost cell retained, not pass",
        )
        queries = row["queries"]
        expected_count = 8 if ctx == "repeat8" else 2
        require(len(queries) == expected_count, "cost query count")
        for i, q in enumerate(queries):
            model = self.model(
                self.model_path(lane, SEEDS[0], "R")
                if ctx == "trained_epoch" and i
                else self.run / "frozen_models" / (lane + ".bin")
            )
            validate_search(q, ARMS[label], cap, model)
        life = row["native_process"]
        self.process(life)
        require(
            row["allin_cpu_ns"] == life["cpu_ns"] + row["client_cpu_ns"],
            "cost all-in CPU sum",
        )
        number(row["allin_cpu_ns"], "all-in CPU", 1)
        number(row["allin_wall_ns"], "all-in wall", 1)
        require(
            row["physical_calls"] == sum(q["evaluator_calls"] for q in queries),
            "cost physical total",
        )
        require(
            row["logical_iterations"] == sum(q["iterations"] for q in queries),
            "cost logical total",
        )
        log = self.native_log(
            self.run / "cost153/logs" / (ident + ".jsonl"), expected_count
        )
        require(
            log["signatures"] == [native_signature(q) for q in queries],
            "cost receipt/raw log",
        )
        root = self.roots(lane, "calibration")[0]
        for i, req in enumerate(log["requests"]):
            history = root["history"] + (
                [root["state"]["legal"][0]["move_id"]]
                if i and ctx == "forward_descendant"
                else []
            )
            require(
                req["history"] == history
                and req["seed"] == science_seed("cost", lane, ctx, cap),
                "cost context/root/seed",
            )
        require(
            log["spawns"] == 1 and log["exits"][0]["cpu_ns"] == life["cpu_ns"],
            "cost process attempt ledger",
        )
        if rep:
            self.rep_cost[rep, lane, ctx, cap, label] = row
        else:
            self.cost_logs += len(queries)
            self.cost[lane, ctx, cap, label] = row
        self.raw_catalog[ident] = path
        self.cost_start_times[rep, ident] = log["spawn_times"][0]
        return row

    def costs_section(self):
        for lane in self.lanes:
            for ctx in CONTEXTS:
                for cap in CAPS:
                    for label in ARMS:
                        self.attempt(
                            f"cost/{lane}/{ctx}/{cap}/{label}",
                            lambda lane=lane, ctx=ctx, cap=cap, label=label: (
                                self.cost_one(lane, ctx, cap, label)
                            ),
                        )
        if len(self.cost) != 1104:
            raise MissingEvidence(
                "all 1104 independently reconciled cost cells are required"
            )
        require(self.cost_logs == 3864, "actual cost query count")
        pairs = []
        equal_queries = 0
        for lane in self.lanes:
            for ctx in CONTEXTS:
                for cap in CAPS:
                    for base, alt in (("F", "L"), ("P", "R")):
                        b, a = (
                            self.cost[lane, ctx, cap, base],
                            self.cost[lane, ctx, cap, alt],
                        )
                        if base == "F":
                            for qa, qb in zip(a["queries"], b["queries"]):
                                require(
                                    all(
                                        qa[k] == qb[k]
                                        for k in ("policy", "chosen", "root_value")
                                    ),
                                    "F/L exact output null",
                                )
                                equal_queries += 1
                        pairs.append(
                            dict(
                                lane=lane,
                                family=family(lane),
                                context=ctx,
                                cap=cap,
                                comparison=alt + "/" + base,
                                cpu_ratio=a["allin_cpu_ns"] / b["allin_cpu_ns"],
                                wall_ratio=a["allin_wall_ns"] / b["allin_wall_ns"],
                                physical_ratio=a["physical_calls"]
                                / max(1, b["physical_calls"]),
                                logical_ratio=a["logical_iterations"]
                                / max(1, b["logical_iterations"]),
                                base_id=b["cell"]["id"],
                                candidate_id=a["cell"]["id"],
                            )
                        )
        require(len(pairs) == 552 and equal_queries == 966, "paired cell/query counts")
        supplied = self.read(self.d / "COST_PAIRS153.json")
        key = lambda row: (row["lane"], row["context"], row["cap"], row["comparison"])
        close(sorted(supplied, key=key), sorted(pairs, key=key), "published cost pairs")
        summary = {}
        for comp in ("L/F", "R/P"):
            selected = [r for r in pairs if r["comparison"] == comp]
            summary[comp] = {
                ctx: {
                    k: statistics.median(r[k] for r in selected if r["context"] == ctx)
                    for k in (
                        "cpu_ratio",
                        "wall_ratio",
                        "physical_ratio",
                        "logical_ratio",
                    )
                }
                for ctx in CONTEXTS
            }
            means = {
                f: statistics.mean(
                    math.log2(r["cpu_ratio"]) for r in selected if r["family"] == f
                )
                for f in FAMILIES
            }
            summary[comp].update(
                family_mean_log2_cpu=means,
                macro_mean_log2_cpu=statistics.mean(means.values()),
            )
        self.cost_summary = summary
        return dict(
            cells=1104,
            native_queries=3864,
            pairs=552,
            L_F_pairs=276,
            R_P_pairs=276,
            exact_F_L_query_outputs=966,
            summary=summary,
            allin_cpu_ns=sum(r["allin_cpu_ns"] for r in self.cost.values()),
        )

    def game_one(self, lane, oi, kind, seed, side):
        ident = f"{kind}-{lane}-{oi}-{seed}-{side}"
        row = self.read(self.learn / "games" / (ident + ".json"))
        self.binding(row)
        spec = dict(
            kind=kind,
            lane=lane,
            opening_index=oi,
            opening=self.roots(lane, "play")[oi],
            seed=seed,
            candidate_player=side,
            id=ident,
        )
        require(
            row["id"] == ident and row["spec"] == spec, "native game exact spec/opening"
        )
        models = {
            p: self.model(self.model_path(lane, seed, "R" if p == side else "P"))
            if kind == "weight"
            else self.model(self.run / "frozen_models" / (lane + ".bin"))
            for p in (1, -1)
        }
        close(
            row["model_identities"],
            {str(p): m for p, m in models.items()},
            "game model identities",
        )
        alias = kind == "weight" and models[1]["sha256"] == models[-1]["sha256"]
        require(
            row["alias_null_control"] is alias
            and row["strength_credit_eligible"] is (not alias),
            "alias strength credit",
        )
        history = list(spec["opening"]["history"])
        for i, move in enumerate(row["moves"]):
            require(
                move["ply"] == i and move["history"] == history,
                "game move/history sequence",
            )
            player = move["player"]
            arm = (
                "reinvest153" if kind == "search" and player == side else "physical153"
            )
            require(move["arm"] == arm and player in models, "game player/arm")
            validate_search(move["search"], arm, 16, models[player])
            history.append(move["search"]["chosen"]["move_id"])
        require(
            len(row["moves"]) <= (128 if family(lane) == "go" else 120), "game ply cap"
        )
        status, value = row["status"], row.get("candidate_outcome")
        require(
            status in ("completed", "censored", "void", "error"),
            "unfinished native game receipt",
        )
        life = row["native_process"]
        self.process(life, clean=False)
        require(
            row["native_exit_valid"] is (life["exit_code"] == 0),
            "native exit valid declaration",
        )
        if status == "completed":
            require(
                type(value) in (int, float) and value in (-1, 0, 1), "completed WDL"
            )
            require(
                life["exit_code"] == 0 and row.get("terminal") is True,
                "scored native process/terminal",
            )
            require(
                row["last_state"]["terminal"]
                and not row["last_state"]
                .get("metadata", {})
                .get("japanese_cycle_void"),
                "terminal/void scoring",
            )
            require(
                value
                == row["last_state"]["outcome_first"] * side
                == row["outcome_first"] * side,
                "native score perspective",
            )
            require(row["last_state"]["history"] == history, "completed final history")
        else:
            require(value is None, "unknown/failed game scored")
        require(row["allin_cpu_ns"] >= life["cpu_ns"], "game CPU lifecycle lower bound")
        log = self.native_log(
            self.learn / "logs/games" / (ident + ".jsonl"), allow_failure=True
        )
        require(
            log["spawns"] == 1 and log["exits"][0]["cpu_ns"] == life["cpu_ns"],
            "game process ledger",
        )
        recorded = [native_signature(m["search"]) for m in row["moves"]]
        require(
            log["signatures"][: len(recorded)] == recorded,
            "game search/raw log sequence",
        )
        if status == "completed":
            require(
                len(recorded) == len(log["signatures"])
                and not log["failures"]
                and not log["inflight"],
                "scored game unfinished native work",
            )
        unknown = bool(log["unknown"] or log["inflight"])
        require(
            row["answered_physical_evaluator_calls"] == log["known"],
            "game known physical calls",
        )
        require(
            row["unreported_answered_search_calls"] == log["unknown"]
            and row["physical_evaluator_calls_unknown"] is unknown,
            "unknown work declaration",
        )
        require(
            row["complete_physical_evaluator_calls"]
            == (None if unknown else log["known"]),
            "unknown physical work must remain null",
        )
        self.games.append(row)
        self.raw_catalog[ident] = self.learn / "games" / (ident + ".json")
        return row

    def games_section(self):
        for lane in self.lanes:
            for oi in range(2):
                for kind in ("weight", "search"):
                    for seed in SEEDS if kind == "weight" else (0,):
                        for side in (1, -1):
                            self.attempt(
                                f"game/{kind}/{lane}/{oi}/{seed}/{side}",
                                lambda lane=lane, oi=oi, kind=kind, seed=seed, side=side: (
                                    self.game_one(lane, oi, kind, seed, side)
                                ),
                            )
        if len(self.games) != 276:
            raise MissingEvidence(
                "all 276 independently reconciled native game receipts are required"
            )
        result = {}
        for kind, count in (("weight", 184), ("search", 92)):
            raw = [r for r in self.games if r["spec"]["kind"] == kind]
            require(len(raw) == count, "game kind count")
            eligible = [r for r in raw if r["strength_credit_eligible"]]
            fam = {
                f: bounds([r for r in eligible if family(r["spec"]["lane"]) == f])
                for f in FAMILIES
            }
            result[kind] = dict(
                raw=bounds(raw),
                eligible=bounds(eligible),
                alias_null_count=len(raw) - len(eligible),
                families=fam,
                macro_completion_bounds=[
                    statistics.mean(v["bounds"][i] for v in fam.values())
                    for i in (0, 1)
                ],
            )
        self.native_game_summary = result
        return dict(
            count=276,
            by_kind=result,
            statuses=dict(collections.Counter(r["status"] for r in self.games)),
            completion_interval_is_not_confidence_interval=True,
        )

    def results_section(self):
        if len(self.cost) != 1104 or len(self.fits) != 184 or len(self.games) != 276:
            raise MissingEvidence("raw science sections incomplete")
        row = self.read(self.d / "RESULTS153.json")
        self.binding(row)
        require(row["binary_sha256"] == self.plan["binary_sha256"], "result binary")
        require(
            row["cost_cells"] == 1104
            and row["cost_pairs"] == 552
            and row["fixed_logical_cost_trace_pairs"] == 276,
            "reported cost counts",
        )
        close(row["cost_summary"], self.cost_summary, "reported cost summary")
        close(row["native_games"], self.native_game_summary, "reported game summary")
        diffs = []
        for lane in self.lanes:
            for seed in SEEDS:
                p, r = self.fits[lane, seed, "P"], self.fits[lane, seed, "R"]
                diffs.append(
                    dict(
                        lane=lane,
                        family=family(lane),
                        seed=seed,
                        alias=p["final_sha256"] == r["final_sha256"],
                        reference_test_loss_P_minus_R=p["heldout_reference"]["test"][
                            "loss"
                        ]
                        - r["heldout_reference"]["test"]["loss"],
                    )
                )
        means = {
            f: statistics.mean(
                d["reference_test_loss_P_minus_R"] for d in diffs if d["family"] == f
            )
            for f in FAMILIES
        }
        expected = dict(
            fits=184,
            updates_per_fit=48,
            all_changed=True,
            FL_equal_models=46,
            PR_alias_models=sum(d["alias"] for d in diffs),
            common_reference_loss_differences=diffs,
            mean_test_loss_P_minus_R=statistics.mean(
                d["reference_test_loss_P_minus_R"] for d in diffs
            ),
            median_test_loss_P_minus_R=statistics.median(
                d["reference_test_loss_P_minus_R"] for d in diffs
            ),
            family_mean_test_loss_P_minus_R=means,
            macro_family_test_loss_P_minus_R=statistics.mean(means.values()),
        )
        close(row["training"], expected, "reported training")
        promotions = sum(
            q["memory"].get("promotions", 0)
            for r in self.cost.values()
            for q in r["queries"]
        )
        require(row["cost_promotion_event_sum"] == promotions, "promotion event sum")
        return dict(
            training=expected,
            promotion_events=promotions,
            no_improvement_inference=True,
        )

    def replications_section(self):
        if len(self.cost) != 1104:
            raise MissingEvidence(
                "canonical costs must reconcile before replication analysis"
            )
        plan = self.read(self.d / "REPRO_PLAN153.json")
        self.repro_sha = self.sha(self.d / "REPRO_PLAN153.json")
        require(
            plan["schema"] == "origin153_timing_replication_plan/v1"
            and plan["replications"] == [1, 2],
            "timing replication plan",
        )
        require(
            plan["workers"] == 1 and plan["canonical_cells_per_window"] == 1104,
            "serial replication count",
        )
        require(
            plan["orders"]
            == {"1": "frozen canonical order", "2": "reverse canonical order"},
            "replication order declaration",
        )
        for key, expected in (
            ("parent_plan_sha256", self.plan_sha),
            ("parent_driver_sha256", self.plan["driver_sha256"]),
            ("binary_sha256", self.plan["binary_sha256"]),
            ("panel_sha256", self.plan["panel_sha256"]),
            ("scoring_sha256", self.plan["scoring_sha256"]),
            ("replication_driver_sha256", self.sha(self.d / "reproduce153.py")),
            ("original_results_sha256", self.sha(self.d / "RESULTS153.json")),
        ):
            require(plan[key] == expected, "replication provenance " + key)
        original = {
            r["cell"]["id"]: self.sha(
                self.run / "cost153" / (r["cell"]["id"] + ".json")
            )
            for r in self.cost.values()
        }
        require(
            plan["original_raw"] == original,
            "original timing observations changed or omitted",
        )
        canonical_order = []
        for i, lane in enumerate(self.lanes):
            for j, ctx in enumerate(CONTEXTS):
                for k, cap in enumerate(CAPS):
                    labels = list(ARMS)
                    offset = (i + j + k) % 4
                    labels = labels[offset:] + labels[:offset]
                    canonical_order.extend(
                        f"{lane}-{ctx}-{cap}-{label}" for label in labels
                    )
        for rep in (1, 2):
            run = self.read(self.d / f"REPRO_RUN{rep}_153.json")
            require(
                run["replication"] == rep
                and run["completed"] == 1104
                and run["replication_plan_sha256"] == self.repro_sha,
                "replication run receipt",
            )
            number(run["client_cpu_ns"], "replication supervisor CPU", 0)
            number(run["wall_ns"], "replication wall", 0)
            for lane in self.lanes:
                for ctx in CONTEXTS:
                    for cap in CAPS:
                        for label in ARMS:
                            self.attempt(
                                f"replication{rep}/{lane}/{ctx}/{cap}/{label}",
                                lambda lane=lane, ctx=ctx, cap=cap, label=label, rep=rep: (
                                    self.cost_one(lane, ctx, cap, label, rep)
                                ),
                            )
            observed = [
                key[1]
                for key in sorted(
                    (key for key in self.cost_start_times if key[0] == rep),
                    key=lambda key: self.cost_start_times[key],
                )
            ]
            expected = [
                f"rep{rep}--{ident}"
                for ident in (
                    canonical_order if rep == 1 else reversed(canonical_order)
                )
            ]
            if len(observed) != 1104:
                raise MissingEvidence(
                    f"all 1104 valid replication {rep} cells are required"
                )
            require(
                observed == expected,
                "actual serial native spawn order differs from declared replication order",
            )
        require(len(self.rep_cost) == 2208, "timing replication actual cell count")
        allraw = dict(original)
        allpairs = []
        windows = []
        trace_differences = collections.Counter()
        for rep in (0, 1, 2):
            index = (
                self.cost
                if rep == 0
                else {
                    (lane, ctx, cap, label): row
                    for (r, lane, ctx, cap, label), row in self.rep_cost.items()
                    if r == rep
                }
            )
            for key, row in index.items():
                ident = row["cell"]["id"]
                allraw[ident] = self.sha(self.run / "cost153" / (ident + ".json"))
                traces = [
                    (q["policy"], q["chosen"], q["root_value"]) for q in row["queries"]
                ]
                base_traces = [
                    (q["policy"], q["chosen"], q["root_value"])
                    for q in self.cost[key]["queries"]
                ]
                if rep and traces != base_traces:
                    trace_differences[f"rep{rep}:{key[3]}"] += 1
            pairs = []
            for lane in self.lanes:
                for ctx in CONTEXTS:
                    for cap in CAPS:
                        for base, alt in (("F", "L"), ("P", "R")):
                            b, a = (
                                index[lane, ctx, cap, base],
                                index[lane, ctx, cap, alt],
                            )
                            if base == "F":
                                require(
                                    all(
                                        (qa["policy"], qa["chosen"], qa["root_value"])
                                        == (
                                            qb["policy"],
                                            qb["chosen"],
                                            qb["root_value"],
                                        )
                                        for qa, qb in zip(a["queries"], b["queries"])
                                    ),
                                    "replicated fixed-logical trace null",
                                )
                            pairs.append(
                                dict(
                                    replication=rep,
                                    lane=lane,
                                    family=family(lane),
                                    context=ctx,
                                    cap=cap,
                                    comparison=alt + "/" + base,
                                    cpu_ratio=a["allin_cpu_ns"] / b["allin_cpu_ns"],
                                    wall_ratio=a["allin_wall_ns"] / b["allin_wall_ns"],
                                    physical_ratio=a["physical_calls"]
                                    / max(1, b["physical_calls"]),
                                    logical_ratio=a["logical_iterations"]
                                    / max(1, b["logical_iterations"]),
                                    base_id=b["cell"]["id"],
                                    candidate_id=a["cell"]["id"],
                                )
                            )
            summary = {}
            for comp in ("L/F", "R/P"):
                selected = [p for p in pairs if p["comparison"] == comp]
                means = {
                    f: statistics.mean(
                        math.log2(p["cpu_ratio"]) for p in selected if p["family"] == f
                    )
                    for f in FAMILIES
                }
                contexts = {
                    ctx: {
                        k: statistics.median(
                            p[k] for p in selected if p["context"] == ctx
                        )
                        for k in (
                            "cpu_ratio",
                            "wall_ratio",
                            "physical_ratio",
                            "logical_ratio",
                        )
                    }
                    for ctx in CONTEXTS
                }
                summary[comp] = dict(
                    family_mean_log2_cpu=means,
                    macro_mean_log2_cpu=statistics.mean(means.values()),
                    contexts=contexts,
                )
            windows.append(dict(replication=rep, cells=1104, summary=summary))
            allpairs.extend(pairs)
        pooled = {}
        for comp in ("L/F", "R/P"):
            means = [w["summary"][comp]["macro_mean_log2_cpu"] for w in windows]
            mean = statistics.mean(means)
            pooled[comp] = dict(
                macro_mean_log2_cpu=mean,
                geometric_cpu_ratio=2**mean,
                allocation_cost_score=max(-1.0, min(1.0, -0.25 * mean)),
                window_macro_log2_cpu=means,
                families={
                    f: statistics.mean(
                        w["summary"][comp]["family_mean_log2_cpu"][f] for w in windows
                    )
                    for f in FAMILIES
                },
            )
        result = self.read(self.d / "REPRO_RESULTS153.json")
        require(
            result["status"] == "completed"
            and result["replication_plan_sha256"] == self.repro_sha
            and result["parent_plan_sha256"] == self.plan_sha
            and result["binary_sha256"] == self.plan["binary_sha256"],
            "replication results provenance",
        )
        require(
            result["raw_cells"] == 3312
            and result["paired_comparisons"] == 1656
            and result["fixed_logical_equal_pairs"] == 828,
            "replication result counts",
        )
        require(
            result["raw_id_sha_map"] == allraw,
            "replication raw semantic identities/SHA dedup",
        )
        close(result["windows"], windows, "replication windows")
        close(result["pooled"], pooled, "equal-window/family pooled cost")
        require(
            result["across_window_trace_difference_cells"] == dict(trace_differences),
            "reported cross-window trace changes",
        )
        pair_key = lambda r: (
            r["replication"],
            r["lane"],
            r["context"],
            r["cap"],
            r["comparison"],
        )
        close(
            sorted(self.read(self.d / "REPRO_PAIRS153.json"), key=pair_key),
            sorted(allpairs, key=pair_key),
            "replication pair ledger",
        )
        self.repro_pooled = pooled
        self.repro_raw = allraw
        return dict(
            raw_cells=3312,
            new_timing_cells=2208,
            paired_comparisons=1656,
            fixed_logical_equal_pairs=828,
            actual_replication_orders_verified=True,
            pooled=pooled,
            across_window_trace_difference_cells=dict(trace_differences),
            new_game_evidence=0,
            scope="three correlated serial timing windows; no confidence interval",
        )

    @staticmethod
    def ext_tally(rows):
        out = dict(
            N=len(rows),
            W=0,
            D=0,
            L=0,
            unscored=0,
            zero_opponent_search_wins=0,
            wins_after_opponent_search=0,
            zero_external_move_wins=0,
            external_moves=0,
            external_searches=0,
        )
        for row in rows:
            v = row["native_wdl"]
            out["unscored" if v is None else {-1: "L", 0: "D", 1: "W"}[v]] += 1
            out["zero_opponent_search_wins"] += (
                row.get("zero_opponent_search_win") is True
            )
            out["wins_after_opponent_search"] += (
                row.get("win_after_opponent_search") is True
            )
            out["zero_external_move_wins"] += bool(row.get("zero_external_move_win"))
            out["external_moves"] += row.get("external_move_count", 0)
            out["external_searches"] += row.get("external_search_count", 0)
        out["statuses"] = dict(collections.Counter(r["status"] for r in rows))
        return out

    def external_one(self, cell, plan, binding):
        path = self.ext / (cell["id"] + ".json")
        row = self.read(path)
        require(
            row["cell"] == cell
            and row["plan_sha256"] == self.sha(self.ext / "PLAN.json"),
            "external cell/plan",
        )
        require(
            row["binding_sha256"] == self.sha(self.ext / "BINDINGS.json")
            and row["source_binding"] == binding["source_binding"],
            "external source/binding",
        )
        require(row["binary_sha256"] == self.plan["binary_sha256"], "external binary")
        bound = binding["models"][cell["lane"]]
        model = self.model(bound["path"])
        require(
            row["model_sha256"] == bound["sha256"] == model["sha256"], "external model"
        )
        require(
            row["fit_receipt_sha256"] == bound["fit_receipt_sha256"],
            "external fit receipt",
        )
        require(row["opening"] == plan["openings"][cell["lane"]], "external opening")
        status, score = row["status"], row.get("native_wdl")
        require(
            status in EXT_SCORED | EXT_UNSCORED, "unfinished/unknown external status"
        )
        if status in EXT_SCORED:
            require(
                type(score) in (int, float) and score in (-1, 0, 1),
                "external valid WDL",
            )
            require(
                row.get("native_exitcode") == 0 and "native_close_error" not in row,
                "scored native close failed",
            )
            require("external_close_error" not in row, "scored external close failed")
            require(
                row.get("external_exitcode") == 0
                if cell["engine"] in SPAWNED
                else cell["engine"] in ("Pons", "OpenSpiel")
                and row.get("external_exitcode") in (None, 0),
                "scored external exit",
            )
            require(
                row["opening_replay_completed"] is True,
                "scored game opening not replayed",
            )
            if status == "TERMINAL_GNU_ADJUDICATED":
                require(
                    row["adjudication"]["board_agreement"] is True,
                    "GNU exact board agreement",
                )
                require(
                    score
                    == row["adjudication"]["outcome_first"] * row["native_player_sign"],
                    "GNU scoring perspective",
                )
            elif status == "EXTERNAL_RESIGNATION":
                require(
                    score == 1
                    and row["resignation_player"] == -row["native_player_sign"],
                    "opponent resignation perspective",
                )
            else:
                state = row["final_native_state"]
                require(
                    state["terminal"]
                    and not state.get("metadata", {}).get("japanese_cycle_void"),
                    "scored external terminal/void",
                )
                require(
                    score == state["outcome_first"] * row["native_player_sign"],
                    "external terminal perspective",
                )
        else:
            require(score is None, "external failure/censor/void scored")
        moves = row["moves"]
        require(len(moves) <= cell["max_plies"], "external ply cap")
        n_native = sum(m["native_turn"] for m in moves)
        n_external = len(moves) - n_native
        require(
            row["native_move_count"] == n_native
            and row["external_move_count"] == n_external,
            "external move counts",
        )
        require(
            row["zero_external_move_win"] is bool(score == 1 and n_external == 0),
            "zero external move win flag",
        )
        searched = row["external_search_count"]
        for field, cond in (
            ("zero_opponent_search_win", searched == 0),
            ("win_after_opponent_search", searched > 0),
        ):
            require(
                row[field]
                == (bool(score == 1 and cond) if cell["panel"] == "core" else None),
                "specialist search credit",
            )
        require(
            row["external_nn_rows"]
            == sum(
                m["receipt"].get("physical_nn_rows", 0)
                for m in moves
                if not m["native_turn"]
            ),
            "external inference row count",
        )
        known = missing = 0
        state = None
        successful = []
        for op in row.get("native_operations", []):
            response = op["receipt"]
            if op["cmd"] == "search":
                r = response.get("search")
                value = r.get("evaluator_calls") if isinstance(r, dict) else None
                if type(value) is int and value >= 0:
                    known += value
                else:
                    missing += 1
                if response.get("ok"):
                    validate_search(r, cell["arm"], 16, model, state)
                    successful.append(native_signature(r))
                    self.search_count += 1
            elif op["cmd"] in ("open", "inspect", "step") and response.get("ok"):
                state = response
        recorded = [
            native_signature(m["receipt"]["native_search"])
            for m in moves
            if m["native_turn"]
        ]
        require(
            successful[: len(recorded)] == recorded, "external move/native operations"
        )
        pending = row.get("unreceipted_native_request")
        inflight = pending is not None and pending.get("cmd") == "search"
        unknown = bool(missing or inflight)
        require(
            row["answered_physical_evaluator_calls"] == known
            and row["unreported_answered_search_calls"] == missing,
            "external physical counts",
        )
        require(
            row["physical_evaluator_calls_unknown"] is unknown
            and row["complete_physical_evaluator_calls"]
            == (None if unknown else known),
            "external unknown work",
        )
        if score is not None:
            require(
                not unknown and len(successful) == len(recorded),
                "scored external unfinished search",
            )
        number(row["runner_process_cpu_ns"], "external parent CPU", 0)
        number(row["child_process_cpu_seconds"], "external child CPU", 0)
        self.external.append(row)
        self.raw_catalog[cell["id"]] = path
        return row

    def external_section(self):
        plan = self.read(self.ext / "PLAN.json")
        binding = self.read(self.ext / "BINDINGS.json")
        require(
            plan["planned_games"] == len(plan["cells"]) == 76, "external planned count"
        )
        cells = plan["cells"]
        require(len({c["id"] for c in cells}) == 76, "duplicate external cell")
        routes = {(c["panel"], c["lane"], c["engine"]) for c in cells}
        require(routes == EXTERNAL_ROUTES, "eight-route heterogeneous coverage")
        for route in routes:
            group = [c for c in cells if (c["panel"], c["lane"], c["engine"]) == route]
            require(
                {(c["arm"], c["own_first"]) for c in group}
                == {
                    (a, s)
                    for a in ("physical153", "reinvest153")
                    for s in (True, False)
                },
                "external arm/color pairing",
            )
            require(
                len(group) == 4 and len({c["seed"] for c in group}) == 1,
                "external paired seeds",
            )
            require(all(c["native_cap"] == 16 for c in group), "external native cap")
        for path, digest in plan["locks"].items():
            require(self.sha(path) == digest, "external locked source/runtime: " + path)
        source = binding["source_binding"]
        helper = (
            self.root
            / "docs/research/quartz_origin152_adaptive_memory_20261204/external152.py"
        )
        require(
            source
            == dict(
                source_path=str(self.d / "external153.py"),
                source_sha256=plan["locks"][str(self.d / "external153.py")],
                helper_path=str(helper),
                helper_sha256=plan["locks"][str(helper)],
                source_commit=plan["source_commit"],
                native_protocol="--state152",
            ),
            "external exact source binding",
        )
        require(
            source["source_sha256"] == self.sha(source["source_path"])
            and source["helper_sha256"] == self.sha(source["helper_path"]),
            "external adapter/helper source identity",
        )
        require(
            binding["plan_sha256"] == self.sha(self.ext / "PLAN.json")
            and not binding["blocked"],
            "external binding plan/completeness",
        )
        release = self.read(self.d / "RELEASE153.json")
        require(
            release.get("external_games") is True
            and release["binary_sha256"] == self.plan["binary_sha256"],
            "external scientific release",
        )
        require(
            set(binding["models"]) == set(plan["openings"]), "external model routes"
        )
        parent = self.run.parent / "quartz_origin152_adaptive_memory_run_20261204"
        old_plan = self.read(parent / "external152/PLAN.json")
        require(
            plan["inherited_opening_plan_sha256"]
            == self.sha(parent / "external152/PLAN.json"),
            "inherited external plan SHA",
        )
        require(
            plan["openings"] == old_plan["openings"]
            and plan["opening_evidence"] == old_plan["opening_evidence"],
            "inherited external openings/evidence",
        )
        for lane, bound in binding["models"].items():
            if (lane, SEEDS[0], "R") not in self.fits:
                raise MissingEvidence(
                    "selected external R fit has not reconciled: " + lane
                )
            fit = self.fits[lane, SEEDS[0], "R"]
            path = self.model_path(lane, SEEDS[0], "R")
            require(
                bound["path"] == str(path) and bound["sha256"] == fit["final_sha256"],
                "selected external R model",
            )
            require(
                bound["fit_receipt_sha256"] == self.sha(path.with_suffix(".fit.json")),
                "bound actual fit receipt",
            )
            for key in ("plan_sha256", "teacher_sha256", "initial_sha256"):
                entry = bound["provenance"][key]
                require(
                    entry["sha256"] == fit[key] == self.sha(entry["path"]),
                    "external actual fit input provenance",
                )
        replay = self.read(self.ext / "OPENING_REPLAY153.json")
        require(
            replay["status"] == "VERIFIED"
            and replay["plan_sha256"] == self.sha(self.ext / "PLAN.json"),
            "opening replay receipt",
        )
        for r in replay["rows"]:
            require(
                r["current_state_identity"] == r["old_state_identity"]
                and r["native_exitcode"] == 0,
                "opening replay parity/exit",
            )
            require(self.sha(r["log"]) == r["log_sha256"], "opening replay raw log")
        self.read(self.ext / "SPECIALIST_PROBES.json")
        for cell in cells:
            self.attempt(
                "external/" + cell["id"],
                lambda cell=cell: self.external_one(cell, plan, binding),
            )
        if len(self.external) != 76:
            raise MissingEvidence(
                "all 76 independently reconciled external receipts are required"
            )
        summary = self.read(self.ext / "SUMMARY.json")
        require(
            summary["planned"] == summary["executed"] == 76
            and summary["complete"] is True,
            "external summary counts",
        )
        require(
            summary["priority_score"] == 0
            and summary["source_panel_is_reused"] is True,
            "external inference scope",
        )
        close(summary["totals"], self.ext_tally(self.external), "external total tally")
        for key, values, getter in (
            ("by_panel", ("core", "specialist"), lambda r: r["cell"]["panel"]),
            (
                "by_engine",
                sorted({c["engine"] for c in cells}),
                lambda r: r["cell"]["engine"],
            ),
            ("by_arm", ("physical153", "reinvest153"), lambda r: r["cell"]["arm"]),
        ):
            close(
                summary[key],
                {
                    v: self.ext_tally([r for r in self.external if getter(r) == v])
                    for v in values
                },
                key,
            )
        close(
            summary["by_engine_arm"],
            {
                e + "/" + arm: self.ext_tally(
                    [
                        r
                        for r in self.external
                        if r["cell"]["engine"] == e and r["cell"]["arm"] == arm
                    ]
                )
                for e in sorted({c["engine"] for c in cells})
                for arm in ("physical153", "reinvest153")
            },
            "external engine/arm tally",
        )
        mapped = {r["cell"]["id"]: r for r in self.external}
        require(len(summary["receipts"]) == 76, "external receipt index count")
        for item in summary["receipts"]:
            row = mapped[item["id"]]
            require(
                item["sha256"] == self.sha(self.ext / (item["id"] + ".json")),
                "external raw receipt SHA",
            )
            require(
                item["status"] == row["status"]
                and item["native_wdl"] == row["native_wdl"],
                "external indexed outcome",
            )
        starts = sum(bool(r.get("native_operations")) for r in self.external)
        require(
            summary["actual_game_processes_started"] == starts
            and summary["actual_game_coverage_complete"] is (starts == 76),
            "external actual starts scope",
        )
        require(starts == 76, "not all planned external games actually started")
        setups = sorted(self.ext.glob("SETUP-*.json"))
        require(setups, "missing external setup scope receipt")
        for path in setups:
            setup = self.read(path)
            number(setup["setup_parent_cpu_ns"], "external setup parent CPU", 0)
            require(
                "not an all-in CPU total" in setup["setup_cpu_scope"],
                "external setup cost scope",
            )
            require(
                setup["plan_sha256"] == self.sha(self.ext / "PLAN.json")
                and setup["binding_sha256"] == self.sha(self.ext / "BINDINGS.json"),
                "external setup source binding",
            )
        return dict(
            receipts=76,
            actual_starts=starts,
            engine_routes=8,
            tally=self.ext_tally(self.external),
            completion_bounds=bounds(self.external, "native_wdl"),
            scoring_scope="finite diagnostic; reused roots, heterogeneous opponents, no equal-compute claim",
        )

    def stage_artifact(self, artifact, digest):
        path = (self.root / artifact).resolve()
        require(
            path.is_relative_to(self.root), "stage artifact outside project source tree"
        )
        if path.is_file() and self.sha(path) == digest:
            return dict(path=artifact, sha256=digest, resolution="current_file")
        # A later phase may legitimately refine a nonempirical document. Its
        # earlier cited bytes must still be recoverable from the original git
        # history; never silently substitute the current version.
        relative = str(path.relative_to(self.root))
        commits = subprocess.check_output(
            ["git", "log", "--format=%H", "--", relative], cwd=self.root, text=True
        ).splitlines()
        for commit in commits:
            result = subprocess.run(
                ["git", "show", commit + ":" + relative],
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if (
                result.returncode == 0
                and hashlib.sha256(result.stdout).hexdigest() == digest
            ):
                return dict(
                    path=artifact,
                    sha256=digest,
                    resolution="historical_git_blob",
                    commit=commit,
                )
        raise EvidenceError(
            "stage source SHA cannot be resolved in current file or git history: "
            + artifact
        )

    def harness_section(self):
        if not hasattr(self, "repro_pooled") or len(self.external) != 76:
            raise MissingEvidence(
                "reconciled timing and external evidence required before final harness audit"
            )
        path = self.d / "MATHHARNESS153.json"
        h = self.read(path)
        require(h["schema"] == "mathharness153/v3", "harness schema")
        rules = self.read(self.d / "ALLOCATION_RULES153.json")
        rules_sha = self.sha(self.d / "ALLOCATION_RULES153.json")
        require(
            rules["schema"] == "origin153_allocation_rules/v1"
            and rules["parent_plan_sha256"] == self.plan_sha,
            "allocation rules/plan identity",
        )
        require(
            rules["driver_sha256"] == self.sha(self.d / "allocate153.py")
            and rules["harness_sha256"] == self.sha(self.d / "harness153.py"),
            "allocation rule source identity",
        )
        require(
            rules["reserve_performance_credit"] is False, "reserve performance credit"
        )
        allocation = self.read(self.d / "ALLOCATION153.json")
        at_credit_path = self.d / "harness_snapshots/EMPIRICAL153.json"
        at_credit = self.read(at_credit_path)
        require(
            allocation["rules_sha256"] == rules_sha
            and allocation["harness_source_sha256"] == rules["harness_sha256"],
            "applied allocation rule/source identity",
        )
        require(
            allocation["empirical_ledger_sha256_at_credit"] == self.sha(at_credit_path),
            "at-credit ledger identity must use the saved snapshot, not subsequently renormalized current weights",
        )
        require(
            at_credit["components"] == h["components"],
            "reserve stages changed empirical components",
        )
        model_map = {
            f"{lane}:{seed}:{label}": self.model(self.model_path(lane, seed, label))[
                "sha256"
            ]
            for lane in self.lanes
            for seed in SEEDS
            for label in ARMS
        }
        fitted_collection_sha = objsha(model_map)
        frozen_search_map = {
            lane: self.model(self.run / "frozen_models" / (lane + ".bin"))["sha256"]
            for lane in self.lanes
        }
        frozen_search_sha = objsha(frozen_search_map)
        maps = self.read(self.d / "ALLOCATION_MODEL_MAPS153.json")
        require(
            maps["trained_models"] == model_map
            and maps["trained_model_map_sha256"] == fitted_collection_sha,
            "published actual fitted model map",
        )
        require(
            maps["frozen_models"] == frozen_search_map
            and maps["frozen_model_map_sha256"] == frozen_search_sha,
            "published actual frozen search model map",
        )
        context_fix = self.read(self.d / "ALLOCATION_CONTEXT_FIX153.json")
        require(
            context_fix["credits_before_correction"] == 0
            and context_fix["cost_or_outcome_scoring_changed"] is False
            and context_fix["scientific_driver_or_raw_data_changed"] is False,
            "pre-credit model-map correction scope",
        )
        require(
            context_fix["new_code_sha256"] == rules["driver_sha256"]
            and context_fix["new_rules_sha256"] == rules_sha,
            "model-map correction source identities",
        )
        old_rules_path = self.d / "ALLOCATION_RULES153_PRIOR_CONTEXT_FIX.json"
        old_code_path = self.run / "coding153/allocate153_pre_context_fix.py"
        require(
            self.sha(old_rules_path) == context_fix["old_rules_sha256"]
            and self.sha(old_code_path) == context_fix["old_code_sha256"],
            "exact explicitly preserved pre-correction archives",
        )
        old_rules = self.read(old_rules_path)
        require(
            old_rules["driver_sha256"] == context_fix["old_code_sha256"],
            "archived rules/code binding",
        )
        require(
            {k: v for k, v in old_rules.items() if k != "driver_sha256"}
            == {k: v for k, v in rules.items() if k != "driver_sha256"},
            "model-map metadata repair altered declared scoring rules",
        )
        parent = h["parent"]
        old = self.read(parent["path"])
        require(
            parent["head"] == self.plan["parent"]
            and parent["sha256"] == self.sha(parent["path"]),
            "parent harness identity",
        )
        for key in ("candidates", "context_archive", "empirical_components"):
            require(
                parent[key] == old[key],
                "parent failure/evidence archive changed: " + key,
            )
        require(
            parent["legacy_reference"] == old.get("prior151", {}),
            "legacy reference archive changed",
        )
        contracts = h["contracts"]
        require(
            contracts["proposal_floor"] == 0.2
            and contracts["stage_evidence_is_performance"] is False,
            "harness floor/stage contract",
        )
        for key in (
            "full_cost_and_strength_separate",
            "plan_sha_and_binary_and_rule_and_model_required",
            "semantic_trial_ids_dedup",
            "raw_bytes_identity_map_required",
            "prior_failure_never_erased",
        ):
            require(contracts[key] is True, "harness declared contract " + key)
        bank = h["candidates"]
        require(bank, "empty candidate bank")
        for ident, candidate in bank.items():
            require(candidate["id"] == ident, "candidate key/identity")
            require(
                -4 <= number(candidate["log_priority"], "log priority") <= 4,
                "priority cap",
            )
        maximum = max(c["log_priority"] for c in bank.values())
        normalizer = sum(math.exp(c["log_priority"] - maximum) for c in bank.values())
        for candidate in bank.values():
            expected = 0.8 * math.exp(
                candidate["log_priority"] - maximum
            ) / normalizer + 0.2 / len(bank)
            close(
                candidate["proposal_weight"],
                expected,
                "actual normalized proposal weight",
            )
        close(
            sum(c["proposal_weight"] for c in bank.values()),
            1.0,
            "proposal weights sum",
        )
        history = h["stage_history"]
        require(
            len({s["stage"] for s in history}) == len(history),
            "duplicate harness stage",
        )
        sources = []
        snapshots = []
        for stage in history:
            evidence = h["evidence"][stage["evidence"]]
            require(
                evidence["kind"] != "empirical"
                and evidence["performance_credit"] is False,
                "stage progress converted to performance credit",
            )
            require(
                stage["evidence"] == stage["stage"] + ":" + evidence["sha256"],
                "stage semantic/source identity",
            )
            require(evidence["candidate"] in bank, "stage candidate missing")
            sources.append(
                self.stage_artifact(evidence["artifact"], evidence["sha256"])
            )
            snapshot = self.read(
                self.d / "harness_snapshots" / (stage["stage"] + ".json")
            )
            require(
                snapshot["stage_history"][-1] == stage,
                "stage snapshot/history identity",
            )
            require(
                stage["weights"]
                == {
                    key: c["proposal_weight"]
                    for key, c in snapshot["candidates"].items()
                },
                "stage weight snapshot",
            )
            seq = max(
                (e.get("empirical_sequence", 0) for e in snapshot["evidence"].values()),
                default=0,
            )
            snapshots.append((seq, snapshot))
        empirical = sorted(
            ((eid, e) for eid, e in h["evidence"].items() if e["kind"] == "empirical"),
            key=lambda pair: pair[1]["empirical_sequence"],
        )
        require(
            [e["empirical_sequence"] for _, e in empirical]
            == list(range(1, len(empirical) + 1)),
            "empirical sequence gaps/duplicates",
        )
        expected_kinds = [
            "timing_L_F",
            "timing_R_P",
            "training_reference_proxy",
            "weight_games",
            "search_games",
            "external_diagnostic",
        ]
        require(
            [e["context"]["kind"] for _, e in empirical] == expected_kinds,
            "six declared empirical credits/order",
        )
        require(
            all(at_credit["evidence"].get(eid) == e for eid, e in empirical),
            "empirical events changed after credit",
        )
        components = {}
        physical_keys = set()
        credit_rows = []
        comparisons = set()
        for eid, e in empirical:
            candidate = e["candidate"]
            require(candidate in bank, "empirical candidate identity missing")
            context = e["context"]
            require(
                {
                    "plan_sha256",
                    "binary_sha256",
                    "panel_sha256",
                    "scoring_sha256",
                    "resource_estimand",
                    "kind",
                }
                <= set(context),
                "incomplete empirical context",
            )
            require(
                context["plan_sha256"] in (self.plan_sha, self.repro_sha),
                "empirical plan identity",
            )
            for key in ("binary_sha256", "panel_sha256"):
                require(context[key] == self.plan[key], "empirical context " + key)
            require(
                context["scoring_sha256"] == rules_sha
                and context["frozen_numerics_sha256"] == self.plan["scoring_sha256"],
                "allocation scoring rule versus frozen numerical contract",
            )
            require(
                context["resource_estimand"] and context["kind"],
                "empty evidence estimand/kind",
            )
            ck = objsha(context)
            raw = e["raw_id_sha_map"]
            require(raw, "empty raw evidence map")
            keys = [ck + ":" + key for key in sorted(raw)]
            require(
                eid
                == "empirical:" + hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
                "empirical semantic identity",
            )
            paths = []
            for ident, digest in raw.items():
                source = self.raw_catalog.get(ident)
                if source is None and ident.startswith(
                    ("cost:", "cost/", "game:", "game/")
                ):
                    source = self.raw_catalog.get(ident[5:])
                require(
                    source is not None, "unresolved harness raw semantic ID: " + ident
                )
                require(
                    self.sha(source) == digest, "harness raw SHA mismatch: " + ident
                )
                physical_key = (ck, str(source.resolve()))
                require(
                    physical_key not in physical_keys,
                    "same raw trial recredited under alias in exact context",
                )
                physical_keys.add(physical_key)
                paths.append(source)
                key = ck + ":" + ident
                require(
                    key not in components, "duplicate semantic trial in same context"
                )
                components[key] = eid
            artifact = (self.root / e["artifact"]).resolve()
            require(
                artifact.is_relative_to(self.root)
                and self.sha(artifact) == e["artifact_sha256"],
                "empirical artifact source identity",
            )
            score = number(e["score"], "empirical score")
            require(-1 <= score <= 1, "allocation score cap")
            before = number(e["log_priority_before"], "priority before")
            after = number(e["log_priority_after"], "priority after")
            close(
                after, max(-4.0, min(4.0, before + score)), "recorded priority update"
            )
            # Locate a preceding phase snapshot, then apply only later empirical
            # events for this candidate. This avoids inferring an update order
            # from sorted JSON dictionary keys.
            prior_snapshots = [
                (i, seq, snapshot)
                for i, (seq, snapshot) in enumerate(snapshots)
                if seq < e["empirical_sequence"] and candidate in snapshot["candidates"]
            ]
            require(prior_snapshots, "no preceding candidate-priority snapshot")
            _, prior_seq, snapshot = max(
                prior_snapshots, key=lambda row: (row[1], row[0])
            )
            reconstructed = snapshot["candidates"][candidate]["log_priority"]
            for _, earlier in empirical:
                if (
                    prior_seq < earlier["empirical_sequence"] < e["empirical_sequence"]
                    and earlier["candidate"] == candidate
                ):
                    reconstructed = max(
                        -4.0, min(4.0, reconstructed + earlier["score"])
                    )
            close(before, reconstructed, "empirical priority before/source snapshot")
            comparison = None
            if artifact.name == "REPRO_RESULTS153.json":
                require(
                    all(p.parent == self.run / "cost153" for p in paths),
                    "cost credit contains nongenuine cost trial",
                )
                labels = {p.stem.rsplit("-", 1)[1] for p in paths}
                comparison = (
                    "L/F"
                    if labels == {"F", "L"}
                    else "R/P"
                    if labels == {"P", "R"}
                    else None
                )
                require(
                    comparison is not None, "ambiguous cost comparison in raw credit"
                )
                expected_ids = {
                    ident
                    for ident in self.repro_raw
                    if ident.rsplit("-", 1)[1] in labels
                }
                require(
                    {p.stem for p in paths} == expected_ids and len(paths) == 1656,
                    "cost allocation must contain each three-window semantic trial exactly once",
                )
                close(
                    score,
                    self.repro_pooled[comparison]["allocation_cost_score"],
                    "allocation formula from actual pooled CPU",
                )
                require(
                    candidate == ("N153-C01" if comparison == "L/F" else "N153-R08"),
                    "cost bundle candidate attribution",
                )
                require(
                    context["contrast"] == comparison
                    and context["replication_plan_sha256"] == self.repro_sha,
                    "timing credit exact contrast/plan",
                )
                close(
                    e["metrics"]["three_window"],
                    self.repro_pooled[comparison],
                    "credited pooled cost metrics",
                )
                comparisons.add(comparison)
            else:
                require(candidate == "N153-R08", "noncost candidate attribution")
                kind = context["kind"]
                if kind == "training_reference_proxy":
                    expected = {
                        f"fit:{lane}:{seed}:{label}"
                        for lane in self.lanes
                        for seed in SEEDS
                        for label in ARMS
                    }
                    require(
                        set(raw) == expected and len(raw) == 184 and score == 0,
                        "proxy fit count/non-strength credit",
                    )
                    require(
                        context["model_map_sha256"] == fitted_collection_sha,
                        "training fitted model collection",
                    )
                    require(artifact == self.d / "RESULTS153.json", "training artifact")
                    close(
                        e["metrics"],
                        self.read(self.d / "RESULTS153.json")["training"],
                        "training proxy metrics",
                    )
                elif kind in ("weight_games", "search_games"):
                    game_kind = kind.removesuffix("_games")
                    selected = [r for r in self.games if r["spec"]["kind"] == game_kind]
                    require(
                        set(raw) == {r["id"] for r in selected},
                        "game allocation semantic IDs",
                    )
                    require(
                        len(raw) == (184 if game_kind == "weight" else 92),
                        "game allocation count",
                    )
                    require(
                        context["model_map_sha256"]
                        == (
                            fitted_collection_sha
                            if game_kind == "weight"
                            else frozen_search_sha
                        ),
                        "game context identifies its actual fitted or frozen model collection",
                    )
                    metric = self.native_game_summary[game_kind]
                    lo, hi = metric["macro_completion_bounds"]
                    expected_score = lo if lo > 0 else hi if hi < 0 else 0.0
                    close(
                        score,
                        expected_score,
                        "declared robust completion-interval score",
                    )
                    require(
                        artifact == self.d / "RESULTS153.json", "game score artifact"
                    )
                    close(
                        e["metrics"],
                        dict(
                            metric,
                            interval_status="finite missing-outcome completion interval, not a confidence interval",
                        ),
                        "credited game metrics",
                    )
                elif kind == "external_diagnostic":
                    require(
                        set(raw) == {r["cell"]["id"] for r in self.external}
                        and len(raw) == 76
                        and score == 0,
                        "external diagnostic count/zero allocation",
                    )
                    require(
                        context["external_plan_sha256"]
                        == self.sha(self.ext / "PLAN.json")
                        and context["binding_sha256"]
                        == self.sha(self.ext / "BINDINGS.json"),
                        "external allocation context",
                    )
                    groups = collections.defaultdict(dict)
                    for row in self.external:
                        c = row["cell"]
                        groups[c["panel"], c["lane"], c["own_first"], c["engine"]][
                            c["arm"]
                        ] = row["native_wdl"]
                    paired = []
                    for key, values in groups.items():
                        require(
                            set(values) == {"physical153", "reinvest153"},
                            "external paired contrast",
                        )
                        p, r = values["physical153"], values["reinvest153"]
                        plo, phi = (-1.0, 1.0) if p is None else (p, p)
                        rlo, rhi = (-1.0, 1.0) if r is None else (r, r)
                        paired.append(
                            dict(
                                panel=key[0],
                                lane=key[1],
                                own_first=key[2],
                                engine=key[3],
                                delta_bounds=[rlo - phi, rhi - plo],
                            )
                        )
                    require(len(paired) == 38, "external allocation paired count")
                    metrics = e["metrics"]
                    require(
                        metrics["paired_cells"] == 38, "external paired metrics count"
                    )
                    sort_pair = lambda r: (
                        r["panel"],
                        r["lane"],
                        r["own_first"],
                        r["engine"],
                    )
                    close(
                        sorted(metrics["pairs"], key=sort_pair),
                        sorted(paired, key=sort_pair),
                        "external paired outcome intervals",
                    )
                    close(
                        metrics["paired_game_count_weighted_delta_bounds"],
                        [
                            statistics.mean(r["delta_bounds"][i] for r in paired)
                            for i in (0, 1)
                        ],
                        "external paired aggregate interval",
                    )
                    close(
                        allocation["external_paired_completion"],
                        metrics,
                        "allocation external metrics",
                    )
                else:
                    raise EvidenceError("undeclared empirical credit kind: " + kind)
            credit_rows.append(
                dict(
                    evidence=eid,
                    sequence=e["empirical_sequence"],
                    candidate=candidate,
                    kind=context["kind"],
                    resource_estimand=context["resource_estimand"],
                    raw_trials=len(raw),
                    score=score,
                    comparison=comparison,
                )
            )
        require(
            components == h["components"],
            "component ledger does not bijectively match empirical raw IDs",
        )
        require(
            len(components) == 3848,
            "six heterogeneous credit component counts; not an independent-sample count",
        )
        require(
            comparisons == {"L/F", "R/P"},
            "both frozen cost comparisons must enter cumulative allocation",
        )
        expected_entries = [
            dict(
                evidence=eid,
                candidate=e["candidate"],
                score=e["score"],
                kind=e["context"]["kind"],
                raw_trials=len(e["raw_id_sha_map"]),
                context=e["context"],
            )
            for eid, e in empirical
        ]
        close(
            allocation["entries"], expected_entries, "allocation receipt/event entries"
        )
        require(
            set(allocation["priority_before"]) == set(at_credit["candidates"]),
            "at-credit candidate set",
        )
        reconstructed_after = dict(allocation["priority_before"])
        for _, evidence in empirical:
            candidate = evidence["candidate"]
            close(
                reconstructed_after[candidate],
                evidence["log_priority_before"],
                "at-credit sequential priority before",
            )
            reconstructed_after[candidate] = max(
                -4.0, min(4.0, reconstructed_after[candidate] + evidence["score"])
            )
        close(
            allocation["priority_after"],
            reconstructed_after,
            "at-credit sequential priority after",
        )
        close(
            allocation["priority_after"],
            {k: v["log_priority"] for k, v in at_credit["candidates"].items()},
            "at-credit priority snapshot",
        )
        close(
            allocation["proposal_weights_after"],
            {k: v["proposal_weight"] for k, v in at_credit["candidates"].items()},
            "at-credit weight snapshot",
        )
        for candidate, record in bank.items():
            available = [
                (i, seq, snapshot)
                for i, (seq, snapshot) in enumerate(snapshots)
                if candidate in snapshot["candidates"]
            ]
            require(available, "candidate has no stage provenance")
            _, seq, snapshot = max(available, key=lambda row: row[0])
            value = snapshot["candidates"][candidate]["log_priority"]
            for _, evidence in empirical:
                if (
                    evidence["empirical_sequence"] > seq
                    and evidence["candidate"] == candidate
                ):
                    value = max(-4.0, min(4.0, value + evidence["score"]))
            close(
                record["log_priority"],
                value,
                "current priority reconstructed from stage+empirical events",
            )
        return dict(
            harness_sha256=self.sha(path),
            candidates=len(bank),
            stage_events=len(history),
            empirical_events=len(empirical),
            unique_context_trial_components=len(components),
            credits=credit_rows,
            resolved_stage_sources=sources,
            preserved_parent_sha256=parent["sha256"],
            proposal_floor=0.2,
            allocation_rules_sha256=rules_sha,
            at_credit_ledger_sha256=self.sha(at_credit_path),
            at_credit_candidates=len(at_credit["candidates"]),
            at_credit_weights=allocation["proposal_weights_after"],
            current_weights={k: v["proposal_weight"] for k, v in bank.items()},
            actual_search_frozen_model_map_sha256=frozen_search_sha,
            fitted_model_map_sha256=fitted_collection_sha,
            precredit_model_map_correction_verified=True,
            search_context_model_map_scope="actual frozen search collection; distinct from fitted training/weight collection",
            no_stage_performance_credit=True,
            no_strength_probability_interpretation=True,
        )

    def run_audit(self, scope="full"):
        self.section("plan_sources_corpus", self.plan_section)
        if self.plan is not None and self.panel is not None:
            for name, func in (
                ("teachers", self.teachers_section),
                ("actual_fits", self.fits_section),
                ("costs", self.costs_section),
                ("native_games", self.games_section),
                ("published_science", self.results_section),
            ):
                self.section(name, func)
            if scope == "full":
                self.section("timing_replications", self.replications_section)
                self.section("external_games", self.external_section)
                self.section("cumulative_harness", self.harness_section)
            else:
                self.sections["external_games"] = dict(
                    status="NOT_AUDITED",
                    result="Native-only preliminary scope; no full-study PASS is asserted",
                )
        else:
            self.missing.append(
                dict(
                    scope="all_science_sections",
                    path="valid plan and panel prerequisites unavailable",
                )
            )
        for path, info in self.files.items():
            self.attempt(
                "final_input_stability/" + path, lambda path=path: self.sha(path)
            )
        status = (
            "FAIL" if self.failures else "BLOCKED" if self.missing else "PASS_SCOPED"
        )
        if scope == "native" and status == "PASS_SCOPED":
            status = "PASS_NATIVE_SCOPED"
        return dict(
            schema="origin153_independent_raw_audit/v1",
            status=status,
            requested_scope=scope,
            reviewer="independent mcts_theory agent; stdlib implementation, no driver/analyzer imports",
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            docs=str(self.d),
            run=str(self.run),
            sections=self.sections,
            missing=self.missing,
            failures=self.failures,
            validated_native_search_responses=self.search_count,
            input_manifest=self.files,
            scope="read-only raw reconciliation; PASS is neither performance improvement nor independent replication",
            limitations=[
                "No experiment, training, inference or game is rerun.",
                "Step receipts and hashes are reconciled; gradients and losses are not independently recomputed.",
                "The inherited panel is previously exposed; completion bounds are not confidence intervals.",
                "External setup_parent_cpu_ns excludes setup child CPU; no complete campaign CPU is inferred.",
                "Known failed attempts remain evidence and are never deleted or converted to wins.",
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--run", type=Path)
    parser.add_argument(
        "--scope",
        choices=("full", "native"),
        default="full",
        help="Native-only is explicitly preliminary and never a full-study PASS",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New report path; refuses to overwrite an earlier audit",
    )
    args = parser.parse_args()
    docs = args.docs.resolve()
    run = (
        args.run
        or docs.parents[2].parent / "quartz_origin153_demand_memory_run_20261204"
    )
    if args.output.exists():
        parser.error("report already exists; preserve it and select a new output path")
    audit = Audit(docs, run)
    report = audit.run_audit(args.scope)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(
            report,
            stream,
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")
    print(
        json.dumps(
            dict(
                status=report["status"],
                output=str(args.output.resolve()),
                missing=len(report["missing"]),
                failures=len(report["failures"]),
                sections={k: v["status"] for k, v in report["sections"].items()},
            ),
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] in ("PASS_SCOPED", "PASS_NATIVE_SCOPED") else 2


if __name__ == "__main__":
    raise SystemExit(main())
