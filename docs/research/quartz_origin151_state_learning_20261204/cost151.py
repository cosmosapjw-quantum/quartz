#!/usr/bin/env python3
"""Origin151 complete-pipeline cost metacontroller, kept separate from native MCTS.

This pilot estimates costs and uses a frozen heuristic route. It does not construct
a conditional confidence bound, claim historical A1/C3LI byte identity, or promote
playing strength from call counts. All experiment cells and failures are retained.
"""

from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import math
import os
import random
import resource
import select
import statistics
import struct
import subprocess
import sys
import time

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
RUN = ROOT.parent / "quartz_origin151_state_learning_run_20261204"
ORUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
OUT = RUN / "cost151"
BIN = RUN / "mcts_demo151"
PLAN = D / "cost151_PLAN.json"
LANES = [
    "chess",
    "chess960",
    "go13_cn",
    "go13_jp",
    "go13_kr",
    "go19_cn",
    "go19_jp",
    "go19_kr",
    "go5_cn",
    "go9_cn",
    "go9_jp",
    "go9_kr",
    "gomoku15_caro",
    "gomoku15_free",
    "gomoku15_omok",
    "gomoku15_renju",
    "gomoku15_std",
    "gomoku7",
    "gomoku9",
    "gravity_connect4",
    "hex5",
    "rapfi15",
    "tictactoe",
]
BASE = "54bc86f45301bb51baab0101cfe648b3dd132d5e"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def jread(path):
    return json.loads(Path(path).read_text())


def jwrite(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".partial")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    )
    os.replace(tmp, path)


def jappend(path, obj):
    path = Path(path)
    payload = (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    )
    if path.suffix == ".partial":
        with path.open("a") as f:
            f.write(payload)
    else:
        tmp = Path(str(path) + ".partial")
        tmp.write_bytes(
            (path.read_bytes() if path.exists() else b"") + payload.encode()
        )
        os.replace(tmp, path)


def lines(path):
    with Path(path).open() as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                yield line_no, json.loads(line), line


def archived_history(row):
    ids = row["history"]
    displays = row["history_debug"]
    if len(ids) != len(displays):
        raise ValueError("history policy/display length mismatch")
    return [{"policy_idx": int(i), "display": str(s)} for i, s in zip(ids, displays)]


def feature_key(x):
    return hashlib.sha256(struct.pack("<" + "f" * len(x), *x)).hexdigest()


def cost_summary(
    native_cpu_ns, wrapper_cpu_ns, wall_ns, operation_cpu_ns, search_cpu_ns
):
    native_cpu_ns = int(native_cpu_ns)
    wrapper_cpu_ns = int(wrapper_cpu_ns)
    if min(native_cpu_ns, wrapper_cpu_ns, int(wall_ns)) < 0:
        raise ValueError("negative measured cost")
    return dict(
        native_process_cpu_ns=native_cpu_ns,
        wrapper_process_cpu_ns=wrapper_cpu_ns,
        pipeline_cpu_ns=native_cpu_ns + wrapper_cpu_ns,
        pipeline_wall_ns=int(wall_ns),
        operation_cpu_ns=int(operation_cpu_ns),
        search_cpu_ns=int(search_cpu_ns),
        native_unattributed_cpu_ns=native_cpu_ns - int(operation_cpu_ns),
        accounting="process CPU + wrapper CPU; handler/search clocks are subsets, never added",
    )


def route_action(routes, lane, model_sha):
    r = routes.get(lane, {})
    return (
        r.get("selected_arm", "baseline")
        if r.get("model_sha") == model_sha
        else "baseline"
    )


def select_lane_route(
    records, root_ids, model_sha, repetitions=3, margin=0.05, route_overhead_ns=0
):
    out = dict(
        model_sha=model_sha,
        selected_arm="baseline",
        certified_conditional_lcb=False,
        rule="all planned calibration cells; exact decision agreement; no extra NN; every-root CPU nonincrease; median ratio plus route debit < 1-margin",
        margin=margin,
        route_overhead_ns=route_overhead_ns,
        root_ids=list(root_ids),
        reasons=[],
    )
    lookup = {}
    for r in records:
        k = (r.get("root_id"), r.get("rep"), r.get("arm"))
        if k in lookup:
            out["reasons"].append("duplicate_calibration_cell")
        lookup[k] = r
    ratios = []
    root_ratios = []
    for rid in root_ids:
        rr = []
        digests = set()
        for rep in range(repetitions):
            b = lookup.get((rid, rep, "baseline"))
            c = lookup.get((rid, rep, "candidate"))
            if not b or not c:
                out["reasons"].append("missing_calibration_cell")
                continue
            if any(
                x.get("status") != "OK" or x.get("model_sha") != model_sha
                for x in [b, c]
            ):
                out["reasons"].append("invalid_calibration_cell")
                continue
            if b.get("chosen_move_id") != c.get("chosen_move_id"):
                out["reasons"].append("decision_disagreement")
            if int(c["evaluator_calls"]) > int(b["evaluator_calls"]):
                out["reasons"].append("extra_evaluator_calls")
            digests.update([b.get("history_digest"), c.get("history_digest")])
            if b["pipeline_cpu_ns"] <= 0:
                out["reasons"].append("nonpositive_cpu_denominator")
                continue
            ratio = (c["pipeline_cpu_ns"] + route_overhead_ns) / b["pipeline_cpu_ns"]
            ratios.append(ratio)
            rr.append(ratio)
        if len(digests) > 1:
            out["reasons"].append("root_history_mismatch")
        if len(rr) == repetitions:
            root_ratios.append(statistics.median(rr))
        else:
            out["reasons"].append("incomplete_root")
    if len(root_ids) != 4:
        out["reasons"].append("wrong_root_count")
    if len(ratios) != len(root_ids) * repetitions:
        out["reasons"].append("incomplete_panel")
    out["median_complete_cpu_ratio"] = statistics.median(ratios) if ratios else None
    out["per_root_median_cpu_ratios"] = root_ratios
    if root_ratios and max(root_ratios) > 1:
        out["reasons"].append("a_root_cpu_increase")
    if not ratios or statistics.median(ratios) >= 1 - margin:
        out["reasons"].append("insufficient_cpu_saving")
    out["reasons"] = sorted(set(out["reasons"]))
    if not out["reasons"]:
        out["selected_arm"] = "candidate"
    return out


def clean_env():
    e = os.environ.copy()
    for k in list(e):
        if k.startswith(
            (
                "QUARTZ_ORIGIN",
                "QUARTZ_MEMORY",
                "QUARTZ_NO_BUY",
                "QUARTZ14",
                "QUARTZ150_",
            )
        ):
            e.pop(k)
    e.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        QUARTZ_NO_COMPILE="1",
        QUARTZ_DISABLE_NN_CACHE="1",
        QUARTZ_DISABLE_ASYNC_PIPELINE="1",
        QUARTZ_DISABLE_QIPC_SHM="1",
    )
    return e


class NativeError(RuntimeError):
    pass


class Server:
    def __init__(self, label, binary_sha, timeout=15.0):
        if sha(BIN) != binary_sha:
            raise RuntimeError("native binary changed after readiness freeze")
        self.label = label
        self.timeout = timeout
        self.seq = 0
        self.buf = b""
        self.alive = True
        self.rpc_path = OUT / (label + "_rpc.jsonl.partial")
        if self.rpc_path.exists():
            raise RuntimeError("refuse to replace existing RPC log")
        self.err = (OUT / (label + "_stderr.log")).open("wb")
        self.rusage_start = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.start_wall = time.perf_counter_ns()
        self.start_py = time.process_time_ns()
        self.p = subprocess.Popen(
            [str(BIN), "--state151"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            cwd=ROOT,
            env=clean_env(),
            bufsize=0,
        )
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.clock_getcpuclockid
        fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        fn.restype = ctypes.c_int
        clockid = ctypes.c_int()
        rc = fn(self.p.pid, ctypes.byref(clockid))
        if rc:
            raise RuntimeError("clock_getcpuclockid failed: " + str(rc))
        self.clockid = clockid.value
        self.spawn_cpu_ns = self.cpu_ns()
        self.operations_cpu_ns = 0
        self.search_cpu_ns = 0
        self.nn_calls = 0

    def cpu_ns(self):
        return time.clock_gettime_ns(self.clockid)

    def call(self, request, timeout=None):
        if not self.alive:
            raise NativeError("server already stopped")
        self.seq += 1
        t0 = time.perf_counter_ns()
        p0 = time.process_time_ns()
        n0 = self.cpu_ns()
        receipt = dict(seq=self.seq, request=request)
        try:
            payload = (
                json.dumps(request, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode()
            self.p.stdin.write(payload)
            self.p.stdin.flush()
            end = time.monotonic() + (
                self.timeout if timeout is None else max(0.001, timeout)
            )
            while b"\n" not in self.buf:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("native request timeout")
                ready, _, _ = select.select([self.p.stdout], [], [], remaining)
                if not ready:
                    raise TimeoutError("native request timeout")
                chunk = os.read(self.p.stdout.fileno(), 1048576)
                if not chunk:
                    raise NativeError("native EOF exit=" + str(self.p.poll()))
                self.buf += chunk
            raw, self.buf = self.buf.split(b"\n", 1)
            answer = json.loads(raw)
            if not isinstance(answer, dict):
                raise NativeError("response is not an object")
            receipt["response"] = answer
            receipt["native_process_cpu_ns"] = self.cpu_ns() - n0
            receipt["wrapper_process_cpu_ns"] = time.process_time_ns() - p0
            receipt["request_wall_ns"] = time.perf_counter_ns() - t0
            self.operations_cpu_ns += int(answer.get("operation_process_cpu_ns", 0))
            s = answer.get("search") or {}
            self.search_cpu_ns += int(s.get("process_cpu_ns", 0))
            self.nn_calls += int(s.get("evaluator_calls", 0))
            jappend(self.rpc_path, receipt)
            if answer.get("ok") is not True:
                raise NativeError(
                    "native rejected request: " + str(answer.get("error"))
                )
            return answer
        except Exception as exc:
            if "response" not in receipt:
                receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
                receipt["request_wall_ns"] = time.perf_counter_ns() - t0
                receipt["wrapper_process_cpu_ns"] = time.process_time_ns() - p0
                try:
                    receipt["native_process_cpu_ns"] = self.cpu_ns() - n0
                except Exception:
                    receipt["native_process_cpu_ns"] = None
                jappend(self.rpc_path, receipt)
                self.stop("rpc_failure")
            raise

    def stop(self, reason="normal"):
        if not self.alive:
            return
        self.alive = False
        try:
            last_cpu = self.cpu_ns()
        except Exception:
            last_cpu = None
        try:
            self.p.stdin.close()
            self.p.wait(timeout=2)
        except Exception:
            self.p.kill()
            self.p.wait()
        self.err.close()
        if self.rpc_path.exists():
            os.replace(self.rpc_path, Path(str(self.rpc_path)[:-8]))
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        old = self.rusage_start
        jappend(
            OUT / "server_lifetimes.jsonl",
            dict(
                label=self.label,
                pid=self.p.pid,
                reason=reason,
                exit_code=self.p.returncode,
                requests=self.seq,
                native_clock_last_ns=last_cpu,
                child_user_cpu_ns=round((ru.ru_utime - old.ru_utime) * 1e9),
                child_system_cpu_ns=round((ru.ru_stime - old.ru_stime) * 1e9),
                lifetime_wall_ns=time.perf_counter_ns() - self.start_wall,
                wrapper_cpu_during_lifetime_ns=time.process_time_ns() - self.start_py,
                native_operation_cpu_ns=self.operations_cpu_ns,
                native_search_cpu_ns=self.search_cpu_ns,
                evaluator_calls=self.nn_calls,
                scope="child rusage includes process startup/shutdown and protocol; handler/search clocks are subsets",
            ),
        )


class Pool:
    def __init__(self, binary_sha, prefix):
        self.binary_sha = binary_sha
        self.prefix = prefix
        self.index = 0
        self.server = None

    def get(self):
        if self.server is None or not self.server.alive:
            self.index += 1
            self.server = Server(f"{self.prefix}_{self.index:03d}", self.binary_sha)
        return self.server

    def close(self):
        if self.server:
            self.server.stop()


def initial_options(lane):
    return {"chess960_index": 137} if lane == "chess960" else {}


def make_plan():
    if PLAN.exists():
        raise RuntimeError(
            "plan already exists; preserve it or coordinate a new version"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    plan = dict(
        schema="cost151_plan_v1",
        base=BASE,
        source_path=str(Path(__file__)),
        source_sha=sha(__file__),
        native_binary=str(BIN),
        native_binary_freeze="READY.json before any search",
        model_identity="frozen Origin150 native B/1507 only; no transfer to151 trained models",
        native_arms={"baseline": "baseline_PUCT", "candidate": "full_meta23_transfer"},
        scope="new native transfer, not historical NN7 A1/C3LI byte identity; heuristic cost routing, no strength promotion",
        cap=16,
        repetitions=3,
        calibration_roots_per_lane=4,
        heldout_roots_per_lane=4,
        calibration_queries=552,
        heldout_queries=828,
        games=46,
        workers=1,
        route_rule=dict(
            margin=0.05,
            benchmark_lookup_repetitions=64,
            require_all_planned_cells=True,
            require_equal_chosen_moves=True,
            require_no_extra_nn=True,
            require_each_root_cpu_nonincrease=True,
            unknown_model_fallback="baseline",
            conditional_lcb=False,
        ),
        generation=dict(
            seed_base=1517201,
            max_attempts_per_root=32,
            selection="sorted native legal move IDs, seeded uniform index; nonterminal final state and no archived input hash overlap",
            freshness="exclude exact x256 and typed transcript matches against all archived train/calibration/acceptance/test; no iid or full orbit-disjoint claim",
        ),
        limits=dict(
            request_seconds=15,
            game_seconds=60,
            game_plies_default=120,
            game_plies_gomoku15=225,
        ),
        lanes={},
    )
    for li, lane in enumerate(LANES):
        model = ORUN / "models" / lane / "1507" / "B.bin"
        if not model.exists():
            raise RuntimeError("missing frozen model " + str(model))
        archived = []
        roots = []
        seen = set()
        for split in ["train", "calibration", "acceptance", "test"]:
            path = ORUN / f"{split}_{lane}.jsonl"
            archived.append(dict(split=split, path=str(path), sha=sha(path)))
        for split in ["train", "calibration"]:
            path = ORUN / f"{split}_{lane}.jsonl"
            families = set()
            for line_no, r, raw in lines(path):
                key = (tuple(r["history_debug"]), feature_key(r["x"]))
                if r.get("family") in families or key in seen or not r.get("legal"):
                    continue
                families.add(r.get("family"))
                seen.add(key)
                ri = len(roots)
                roots.append(
                    dict(
                        root_id=f"{lane}_cal{ri}",
                        source_path=str(path),
                        source_sha=sha(path),
                        source_line=line_no,
                        source_line_sha=hashlib.sha256(raw.encode()).hexdigest(),
                        family=r.get("family"),
                        history=archived_history(r),
                        initial_options=initial_options(lane),
                        expected_x=r["x"],
                        expected_feature_sha=feature_key(r["x"]),
                        expected_legal=[
                            dict(policy_idx=int(i), display=str(d))
                            for i, d in zip(r["legal"], r["legal_debug"])
                        ],
                        search_seed=1517101 + li * 1000 + ri,
                    )
                )
                if len(families) == 2:
                    break
        if len(roots) != 4:
            raise RuntimeError("not enough calibration roots for " + lane)
        base_depth = (
            2
            if lane == "tictactoe"
            else 6
            if lane in ["chess", "chess960", "gravity_connect4"]
            or lane.startswith("gomoku15")
            or lane == "rapfi15"
            else 4
        )
        plan["lanes"][lane] = dict(
            model_path=str(model),
            model_sha=sha(model),
            archived=archived,
            calibration_roots=roots,
            initial_options=initial_options(lane),
            heldout=[
                dict(
                    root_id=f"{lane}_held{i}",
                    depth=base_depth + i,
                    generation_seed=1517201 + li * 10000 + i * 100,
                    search_seed=1517301 + li * 1000 + i,
                )
                for i in range(4)
            ],
            game_seed=1517401 + li * 1000,
        )
    jwrite(PLAN, plan)
    (D / "cost151_PLAN.md").write_text(
        "# Cost151: complete-pipeline controller experiment\n\n"
        "Frozen baseline_PUCT versus full_meta23_transfer, same Origin150 B/1507 native model and cap16. "
        "This is a new native transfer, not historical NN7 A1/C3LI byte identity.\n\n"
        "- 23 lanes, four archived calibration roots, three timing repetitions, two arms:552 searches.\n"
        "- Four newly generated heldout histories per lane, three timing repetitions, baseline/candidate/frozen route:828 searches.\n"
        "- One heldout opening per lane, both routed-player colors:46 games, max60 seconds and120 plies (225 for15x15 Gomoku).\n"
        "- Freeze all heldout histories before search; exclude exact archived x256 and transcript overlap, without claiming iid or full symmetry-orbit novelty.\n"
        "- Route per lane/model SHA: all planned calibration decisions agree, no extra NN calls, every-root median complete CPU nonincrease, and overall median saving exceeds5% plus measured lookup debit. Otherwise baseline. This is a heuristic, not a conditional confidence bound.\n"
        "- Linux target-process CPU clock plus wrapper process CPU are the complete measured CPU. Handler/search/model clocks are subsets. Wall time remains separate. Child rusage reconciles startup/shutdown and unallocated overhead.\n"
        "- Routing and model identity freeze before heldout; no route transfer to new151 model weights. All timeouts, failures, censored games, zero-effect routes and decisions are retained.\n"
    )
    print("PLAN", str(PLAN), sha(PLAN), flush=True)
    return plan


def verify_plan(expected=None):
    p = jread(PLAN)
    if expected and sha(PLAN) != expected:
        raise RuntimeError("plan SHA mismatch")
    if sha(__file__) != p["source_sha"]:
        raise RuntimeError("source changed after plan")
    for lane, z in p["lanes"].items():
        if sha(z["model_path"]) != z["model_sha"]:
            raise RuntimeError("model changed " + lane)
        for a in z["archived"]:
            if sha(a["path"]) != a["sha"]:
                raise RuntimeError("archive changed " + lane)
    return p


def legal_signature(legal):
    return sorted((int(x["policy_idx"]), str(x["display"])) for x in legal)


def prepare(p):
    ready_path = OUT / "READY.json"
    if ready_path.exists():
        ready = jread(ready_path)
        if ready["plan_sha"] != sha(PLAN) or ready["binary_sha"] != sha(BIN):
            raise RuntimeError("readiness identity changed")
        return ready
    binary_sha = sha(BIN)
    pool = Pool(binary_sha, "prepare")
    result = dict(
        schema="cost151_roots_v1",
        plan_sha=sha(PLAN),
        binary_sha=binary_sha,
        lanes={},
        scope="No search outcomes consulted in root selection; archive feature/transcript exclusion; actual native replay",
    )
    try:
        for lane, z in p["lanes"].items():
            archived_features = set()
            archived_histories = set()
            for a in z["archived"]:
                for _, r, _ in lines(a["path"]):
                    archived_features.add(feature_key(r["x"]))
                    archived_histories.add(tuple(r["history_debug"]))
            item = dict(
                calibration=[],
                heldout=[],
                generation_attempts=[],
                archived_feature_count=len(archived_features),
                archived_history_count=len(archived_histories),
            )
            used = set()
            for r in z["calibration_roots"]:
                sr = pool.get()
                sid = None
                v = dict(r)
                try:
                    q = sr.call(
                        dict(
                            cmd="open",
                            lane=lane,
                            initial_options=r["initial_options"],
                            history=r["history"],
                        )
                    )
                    sid = q["session_id"]
                    st = sr.call(
                        dict(cmd="inspect", session_id=sid, include_features=True)
                    )
                    x = st["x256"]
                    if len(x) != len(r["expected_x"]):
                        raise NativeError("native feature length mismatch")
                    err = max(
                        (abs(float(a) - float(b)) for a, b in zip(x, r["expected_x"])),
                        default=0.0,
                    )
                    if err > 1e-6:
                        raise NativeError("native feature parity error " + str(err))
                    if legal_signature(st["legal"]) != legal_signature(
                        r["expected_legal"]
                    ):
                        raise NativeError(
                            "typed native legal list differs from archived"
                        )
                    if st["terminal"]:
                        raise NativeError("archived calibration root is terminal")
                    v.update(
                        status="READY",
                        history_digest=st["history_digest"],
                        feature_sha=feature_key(x),
                        max_feature_abs_error=err,
                        current_player=st["current_player"],
                        byte_feature_equal=feature_key(x) == r["expected_feature_sha"],
                    )
                except Exception as exc:
                    v.update(status="BLOCKED_REPLAY", error=str(exc))
                finally:
                    if sid is not None and sr.alive:
                        try:
                            sr.call(dict(cmd="close", session_id=sid))
                        except Exception:
                            pass
                item["calibration"].append(v)
            for spec in z["heldout"]:
                chosen = None
                for attempt in range(p["generation"]["max_attempts_per_root"]):
                    seed = spec["generation_seed"] + attempt
                    rng = random.Random(seed)
                    sr = pool.get()
                    sid = None
                    history = []
                    displays = []
                    rec = dict(root_id=spec["root_id"], attempt=attempt, seed=seed)
                    try:
                        st = sr.call(
                            dict(
                                cmd="open",
                                lane=lane,
                                initial_options=z["initial_options"],
                                history=[],
                            )
                        )
                        sid = st["session_id"]
                        for _ in range(spec["depth"]):
                            if st["terminal"]:
                                break
                            legal = sorted(st["legal"], key=lambda a: int(a["move_id"]))
                            if not legal:
                                raise NativeError("nonterminal empty legal list")
                            a = legal[rng.randrange(len(legal))]
                            history.append(int(a["move_id"]))
                            displays.append(str(a["display"]))
                            st = sr.call(
                                dict(
                                    cmd="step",
                                    session_id=sid,
                                    state_version=st["state_version"],
                                    move_id=int(a["move_id"]),
                                )
                            )
                        if st["terminal"]:
                            rec["status"] = "REJECT_TERMINAL"
                        else:
                            st = sr.call(
                                dict(
                                    cmd="inspect", session_id=sid, include_features=True
                                )
                            )
                            key = feature_key(st["x256"])
                            if key in archived_features:
                                rec["status"] = "REJECT_ARCHIVED_FEATURE"
                            elif tuple(displays) in archived_histories:
                                rec["status"] = "REJECT_ARCHIVED_HISTORY"
                            elif key in used:
                                rec["status"] = "REJECT_DUPLICATE_HELDOUT_FEATURE"
                            else:
                                rec["status"] = "ACCEPT"
                                used.add(key)
                                chosen = dict(
                                    spec,
                                    status="READY",
                                    history=history,
                                    history_debug=displays,
                                    initial_options=z["initial_options"],
                                    history_digest=st["history_digest"],
                                    feature_sha=key,
                                    current_player=st["current_player"],
                                    generation_attempt=attempt,
                                    exact_archived_feature_overlap=False,
                                    exact_archived_history_overlap=False,
                                )
                    except Exception as exc:
                        rec.update(status="GENERATION_ERROR", error=str(exc))
                    finally:
                        if sid is not None and sr.alive:
                            try:
                                sr.call(dict(cmd="close", session_id=sid))
                            except Exception:
                                pass
                    item["generation_attempts"].append(rec)
                    if chosen is not None:
                        break
                item["heldout"].append(
                    chosen
                    or dict(
                        spec,
                        status="BLOCKED_GENERATION",
                        error="all fixed attempts exhausted",
                    )
                )
            result["lanes"][lane] = item
            print(
                "PREPARED",
                lane,
                [x["status"] for x in item["calibration"]],
                [x["status"] for x in item["heldout"]],
                flush=True,
            )
    finally:
        pool.close()
    jwrite(OUT / "ROOTS.json", result)
    ready = dict(
        schema="cost151_ready_v1",
        plan_sha=sha(PLAN),
        source_sha=sha(__file__),
        binary_sha=binary_sha,
        roots_sha=sha(OUT / "ROOTS.json"),
        prepared_before_search=True,
        feature_tolerance=1e-6,
        clock="clock_getcpuclockid(native pid), nanoseconds",
    )
    jwrite(ready_path, ready)
    return ready


def pipeline(pool, p, lane, root, rep, arm, routes=None, phase="heldout"):
    z = p["lanes"][lane]
    record = dict(
        cell_id=f"{phase}__{root['root_id']}__r{rep}__{arm}",
        phase=phase,
        lane=lane,
        root_id=root["root_id"],
        rep=rep,
        arm=arm,
        model_sha=z["model_sha"],
        model_path=z["model_path"],
        plan_sha=sha(PLAN),
        root_status=root["status"],
        status="NOT_RUN",
    )
    if root["status"] != "READY":
        record.update(status="BLOCKED_ROOT", error=root.get("error"))
        return record
    sr = pool.get()
    sid = None
    t0 = time.perf_counter_ns()
    py0 = time.process_time_ns()
    nc0 = sr.cpu_ns()
    oc0 = sr.operations_cpu_ns
    sc0 = sr.search_cpu_ns
    try:
        c0 = time.process_time_ns()
        actual = (
            route_action(routes or {}, lane, z["model_sha"]) if arm == "routed" else arm
        )
        record["route_cpu_ns"] = time.process_time_ns() - c0
        record["executed_arm"] = actual
        st = sr.call(
            dict(
                cmd="open",
                lane=lane,
                initial_options=root["initial_options"],
                history=root["history"],
            )
        )
        sid = st["session_id"]
        version = st["state_version"]
        digest = st["history_digest"]
        if digest != root["history_digest"]:
            raise NativeError("root digest changed from preparation")
        q = sr.call(
            dict(
                cmd="search",
                session_id=sid,
                state_version=version,
                arm=actual,
                iters=p["cap"],
                model_path=z["model_path"],
                seed=root["search_seed"],
            )
        )
        if q["state_version"] != version or q["history_digest"] != digest:
            raise NativeError("search mutated root")
        s = q["search"]
        move = s["chosen"]
        if move is None or int(move["move_id"]) not in {
            int(a["move_id"]) for a in st["legal"]
        }:
            raise NativeError("search returned illegal or absent typed action")
        record.update(
            status="OK",
            history_digest=digest,
            chosen_move_id=int(move["move_id"]),
            chosen=move,
            arm_semantics=s["arm_semantics"],
            evaluator_calls=int(s["evaluator_calls"]),
            root_visits=s.get("root_visits"),
            iterations=s.get("iterations"),
            certificate=s.get("certificate"),
            root_certificate_checked=s.get("root_certificate_checked"),
            search_receipt=s,
        )
    except Exception as exc:
        record.update(
            status="TIMEOUT" if isinstance(exc, TimeoutError) else "EXECUTION_ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
    finally:
        if sid is not None and sr.alive:
            try:
                sr.call(dict(cmd="close", session_id=sid))
            except Exception as exc:
                record.update(status="CLOSE_ERROR", close_error=str(exc))
    try:
        native = sr.cpu_ns() - nc0
    except Exception:
        native = max(0, sr.operations_cpu_ns - oc0)
        record["native_clock_fallback_lower_bound"] = True
    record.update(
        cost_summary(
            native,
            time.process_time_ns() - py0,
            time.perf_counter_ns() - t0,
            sr.operations_cpu_ns - oc0,
            sr.search_cpu_ns - sc0,
        )
    )
    return record


def measure_route_lookup(p):
    dummy = {
        lane: dict(model_sha=z["model_sha"], selected_arm="candidate")
        for lane, z in p["lanes"].items()
    }
    times = []
    for lane, z in p["lanes"].items():
        for _ in range(p["route_rule"]["benchmark_lookup_repetitions"]):
            t = time.process_time_ns()
            route_action(dummy, lane, z["model_sha"])
            times.append(time.process_time_ns() - t)
    return dict(
        count=len(times),
        max_cpu_ns=max(times),
        median_cpu_ns=statistics.median(times),
        scope="calibration-time lookup debit, not a statistical upper confidence bound; actual routed calls measured separately",
    )


def play_game(pool, p, lane, opening, route_player, routes):
    z = p["lanes"][lane]
    game = dict(
        cell_id=f"costgame__{lane}__route_{route_player}",
        phase="cost_games",
        lane=lane,
        opening_id=opening["root_id"],
        route_player=route_player,
        model_sha=z["model_sha"],
        route_arm=route_action(routes, lane, z["model_sha"]),
        plan_sha=sha(PLAN),
        contrast="frozen_route_vs_baseline_PUCT",
        status="NOT_RUN",
        moves=[],
    )
    game["policy_alias"] = game["route_arm"] == "baseline"
    if opening["status"] != "READY":
        game.update(status="BLOCKED_ROOT", error=opening.get("error"))
        return game
    sr = pool.get()
    sid = None
    t0 = time.perf_counter_ns()
    py0 = time.process_time_ns()
    n0 = sr.cpu_ns()
    o0 = sr.operations_cpu_ns
    s0 = sr.search_cpu_ns
    call0 = sr.nn_calls
    cap = (
        p["limits"]["game_plies_gomoku15"]
        if lane.startswith("gomoku15") or lane == "rapfi15"
        else p["limits"]["game_plies_default"]
    )
    deadline = time.monotonic() + p["limits"]["game_seconds"]
    try:
        st = sr.call(
            dict(
                cmd="open",
                lane=lane,
                initial_options=opening["initial_options"],
                history=opening["history"],
            )
        )
        sid = st["session_id"]
        for ply in range(cap):
            if st["terminal"]:
                break
            if time.monotonic() >= deadline:
                game["status"] = "CENSORED_TIME_CAP"
                break
            player = int(st["current_player"])
            turnpy = time.process_time_ns()
            turnn = sr.cpu_ns()
            turnw = time.perf_counter_ns()
            c0 = time.process_time_ns()
            actual = (
                route_action(routes, lane, z["model_sha"])
                if player == route_player
                else "baseline"
            )
            routecpu = time.process_time_ns() - c0
            prior_digest = st["history_digest"]
            version = st["state_version"]
            q = sr.call(
                dict(
                    cmd="search",
                    session_id=sid,
                    state_version=version,
                    arm=actual,
                    iters=p["cap"],
                    model_path=z["model_path"],
                    seed=z["game_seed"] + ply,
                ),
                timeout=min(
                    p["limits"]["request_seconds"],
                    max(0.001, deadline - time.monotonic()),
                ),
            )
            if q["history_digest"] != prior_digest or q["state_version"] != version:
                raise NativeError("game search mutated state")
            search = q["search"]
            chosen = search["chosen"]
            if chosen is None or int(chosen["move_id"]) not in {
                int(a["move_id"]) for a in st["legal"]
            }:
                raise NativeError("illegal chosen move")
            st = sr.call(
                dict(
                    cmd="step",
                    session_id=sid,
                    state_version=version,
                    move_id=int(chosen["move_id"]),
                ),
                timeout=min(
                    p["limits"]["request_seconds"],
                    max(0.001, deadline - time.monotonic()),
                ),
            )
            game["moves"].append(
                dict(
                    ply=ply,
                    player=player,
                    actor="routed" if player == route_player else "baseline",
                    executed_arm=actual,
                    chosen=chosen,
                    search=search,
                    history_digest_before=prior_digest,
                    history_digest_after=st["history_digest"],
                    state_version=st["state_version"],
                    route_cpu_ns=routecpu,
                    native_cpu_ns=sr.cpu_ns() - turnn,
                    wrapper_cpu_ns=time.process_time_ns() - turnpy,
                    wall_ns=time.perf_counter_ns() - turnw,
                    terminal_after=st["terminal"],
                )
            )
        if st["terminal"]:
            first = float(st["outcome_first"])
            if not math.isfinite(first) or first not in [-1.0, 0.0, 1.0]:
                raise NativeError("invalid terminal outcome")
            game.update(
                status="TERMINAL_NATIVE",
                outcome_first=first,
                outcome_black=st.get("outcome_black"),
                player_plus_one=st.get("player_plus_one"),
                routed_wdl=first * route_player,
                terminal_receipt=st,
                terminal_verification="new native referee; no external scoring agreement claim",
            )
        elif game["status"] == "NOT_RUN":
            game["status"] = "CENSORED_PLY_CAP"
        game["final_state"] = st
    except Exception as exc:
        game.update(
            status="TIMEOUT" if isinstance(exc, TimeoutError) else "EXECUTION_ERROR",
            error_type=type(exc).__name__,
            error=str(exc),
        )
    finally:
        if sid is not None and sr.alive:
            try:
                sr.call(dict(cmd="close", session_id=sid))
            except Exception as exc:
                game["close_error"] = str(exc)
    try:
        native = sr.cpu_ns() - n0
    except Exception:
        native = max(0, sr.operations_cpu_ns - o0)
        game["native_clock_fallback_lower_bound"] = True
    game.update(
        cost_summary(
            native,
            time.process_time_ns() - py0,
            time.perf_counter_ns() - t0,
            sr.operations_cpu_ns - o0,
            sr.search_cpu_ns - s0,
        )
    )
    game["evaluator_calls"] = sr.nn_calls - call0
    game["plies"] = len(game["moves"])
    return game


def summary(p, ready, routes):
    cal = [r for _, r, _ in lines(OUT / "calibration.jsonl")]
    held = [r for _, r, _ in lines(OUT / "heldout.jsonl")]
    games = [r for _, r, _ in lines(OUT / "games.jsonl")]

    def totals(rs):
        statuses = {}
        for r in rs:
            statuses[r["status"]] = statuses.get(r["status"], 0) + 1
        return dict(
            records=len(rs),
            statuses=statuses,
            evaluator_calls=sum(r.get("evaluator_calls", 0) for r in rs),
            pipeline_cpu_ns=sum(r.get("pipeline_cpu_ns", 0) for r in rs),
            native_process_cpu_ns=sum(r.get("native_process_cpu_ns", 0) for r in rs),
            wrapper_process_cpu_ns=sum(r.get("wrapper_process_cpu_ns", 0) for r in rs),
            pipeline_wall_ns=sum(r.get("pipeline_wall_ns", 0) for r in rs),
        )

    out = dict(
        schema="cost151_summary_v1",
        plan_sha=sha(PLAN),
        source_sha=sha(__file__),
        binary_sha=ready["binary_sha"],
        roots_sha=ready["roots_sha"],
        route_sha=sha(OUT / "ROUTE.json"),
        calibration=totals(cal),
        heldout=totals(held),
        games=totals(games),
        lanes={},
        status_contract=dict(
            OK="same-root query completed, not a game",
            TERMINAL_NATIVE="legal native game terminal with current native referee",
            CENSORED_PLY_CAP="no terminal at fixed ply cap",
            CENSORED_TIME_CAP="fixed game wall cap",
            TIMEOUT="request timeout retained; not forfeit",
            EXECUTION_ERROR="native/protocol/runtime error retained",
            BLOCKED_ROOT="preparation/replay failed; no query executed",
        ),
        claim_scope="heuristic same-model cost routing; no historical A1/C3LI identity, no valid conditional LCB, no population strength or speedup claim",
        repeated_roots="Three timing repeats per root are not independent game or statistical samples",
        game_cost_scope="per-actor game totals involve possibly different trajectories; not isolated causal overhead",
    )
    for lane, z in p["lanes"].items():
        rs = [r for r in held if r["lane"] == lane]
        gs = [r for r in games if r["lane"] == lane]
        table = {(r["root_id"], r["rep"], r["arm"]): r for r in rs}
        comparisons = {}
        for arm in ["candidate", "routed"]:
            pairs = []
            for root in jread(OUT / "ROOTS.json")["lanes"][lane]["heldout"]:
                for rep in range(p["repetitions"]):
                    b = table.get((root["root_id"], rep, "baseline"))
                    a = table.get((root["root_id"], rep, arm))
                    if b and a and b["status"] == a["status"] == "OK":
                        pairs.append(
                            dict(
                                root_id=root["root_id"],
                                rep=rep,
                                same_decision=b["chosen_move_id"]
                                == a["chosen_move_id"],
                                cpu_ratio=a["pipeline_cpu_ns"] / b["pipeline_cpu_ns"],
                                cpu_delta_ns=a["pipeline_cpu_ns"]
                                - b["pipeline_cpu_ns"],
                                nn_delta=a["evaluator_calls"] - b["evaluator_calls"],
                                wall_ratio=a["pipeline_wall_ns"]
                                / b["pipeline_wall_ns"],
                            )
                        )
            comparisons[arm] = dict(
                pairs=len(pairs),
                decision_agreements=sum(q["same_decision"] for q in pairs),
                median_cpu_ratio=statistics.median(q["cpu_ratio"] for q in pairs)
                if pairs
                else None,
                median_wall_ratio=statistics.median(q["wall_ratio"] for q in pairs)
                if pairs
                else None,
                detail=pairs,
            )
        wins = sum(
            g.get("routed_wdl") == 1 for g in gs if g["status"] == "TERMINAL_NATIVE"
        )
        draws = sum(
            g.get("routed_wdl") == 0 for g in gs if g["status"] == "TERMINAL_NATIVE"
        )
        losses = sum(
            g.get("routed_wdl") == -1 for g in gs if g["status"] == "TERMINAL_NATIVE"
        )
        out["lanes"][lane] = dict(
            model_sha=z["model_sha"],
            route=routes["lanes"][lane],
            heldout_comparisons=comparisons,
            game_totals=totals(gs),
            game_wdl=dict(win=wins, draw=draws, loss=losses),
            policy_alias_games=sum(g["policy_alias"] for g in gs),
            game_paths=[str(OUT / "games" / (g["cell_id"] + ".json")) for g in gs],
        )
    jwrite(OUT / "SUMMARY.json", out)
    jwrite(D / "COST151_RESULTS.json", out)
    return out


def run(p, ready):
    for f in ["calibration.jsonl", "heldout.jsonl", "games.jsonl", "ROUTE.json"]:
        if (OUT / f).exists() or Path(str(OUT / f) + ".partial").exists():
            raise RuntimeError("refuse to overwrite/repeat executed experiment: " + f)
    pool = Pool(ready["binary_sha"], "run")
    startw = time.perf_counter_ns()
    startp = time.process_time_ns()
    ru0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    roots = jread(OUT / "ROOTS.json")
    cal = []
    held = []
    try:
        for li, (lane, z) in enumerate(p["lanes"].items()):
            for ri, r in enumerate(roots["lanes"][lane]["calibration"]):
                for rep in range(p["repetitions"]):
                    order = (
                        ["baseline", "candidate"]
                        if (li + ri + rep) % 2 == 0
                        else ["candidate", "baseline"]
                    )
                    for arm in order:
                        q = pipeline(pool, p, lane, r, rep, arm, phase="calibration")
                        cal.append(q)
                        jappend(OUT / "calibration.jsonl.partial", q)
            print(
                "CALIBRATION",
                lane,
                len([q for q in cal if q["lane"] == lane]),
                flush=True,
            )
        os.replace(OUT / "calibration.jsonl.partial", OUT / "calibration.jsonl")
        debit = measure_route_lookup(p)
        routes = dict(
            schema="cost151_route_v1",
            plan_sha=sha(PLAN),
            binary_sha=ready["binary_sha"],
            calibration_sha=sha(OUT / "calibration.jsonl"),
            lookup=debit,
            frozen_before_heldout=True,
            lanes={},
        )
        for lane, z in p["lanes"].items():
            routes["lanes"][lane] = select_lane_route(
                [q for q in cal if q["lane"] == lane],
                [r["root_id"] for r in roots["lanes"][lane]["calibration"]],
                z["model_sha"],
                p["repetitions"],
                p["route_rule"]["margin"],
                debit["max_cpu_ns"],
            )
        jwrite(OUT / "ROUTE.json", routes)
        route_sha = sha(OUT / "ROUTE.json")
        print(
            "ROUTE_FROZEN",
            route_sha,
            {k: v["selected_arm"] for k, v in routes["lanes"].items()},
            flush=True,
        )
        for li, (lane, z) in enumerate(p["lanes"].items()):
            for ri, r in enumerate(roots["lanes"][lane]["heldout"]):
                for rep in range(p["repetitions"]):
                    arms = ["baseline", "candidate", "routed"]
                    shift = (li + ri + rep) % 3
                    arms = arms[shift:] + arms[:shift]
                    for arm in arms:
                        q = pipeline(
                            pool, p, lane, r, rep, arm, routes["lanes"], phase="heldout"
                        )
                        q["route_sha"] = route_sha
                        held.append(q)
                        jappend(OUT / "heldout.jsonl.partial", q)
            print(
                "HELDOUT", lane, len([q for q in held if q["lane"] == lane]), flush=True
            )
        os.replace(OUT / "heldout.jsonl.partial", OUT / "heldout.jsonl")
        (OUT / "games").mkdir(exist_ok=True)
        for lane, z in p["lanes"].items():
            opening = roots["lanes"][lane]["heldout"][0]
            for player in [1, -1]:
                g = play_game(pool, p, lane, opening, player, routes["lanes"])
                g["route_sha"] = route_sha
                path = OUT / "games" / (g["cell_id"] + ".json")
                jwrite(path, g)
                rec = {
                    k: v
                    for k, v in g.items()
                    if k not in ["moves", "final_state", "terminal_receipt"]
                }
                rec["source_path"] = str(path)
                rec["source_sha"] = sha(path)
                jappend(OUT / "games.jsonl.partial", rec)
                print(
                    "GAME",
                    lane,
                    player,
                    g["status"],
                    g["plies"],
                    g.get("routed_wdl"),
                    flush=True,
                )
        os.replace(OUT / "games.jsonl.partial", OUT / "games.jsonl")
        if sha(OUT / "ROUTE.json") != route_sha:
            raise RuntimeError("frozen route changed during heldout")
    finally:
        pool.close()
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        jwrite(
            OUT / "RUN_TOTALS.json",
            dict(
                elapsed_wall_ns=time.perf_counter_ns() - startw,
                wrapper_process_cpu_ns=time.process_time_ns() - startp,
                native_child_user_cpu_ns=round((ru.ru_utime - ru0.ru_utime) * 1e9),
                native_child_system_cpu_ns=round((ru.ru_stime - ru0.ru_stime) * 1e9),
                scope="actual run process including routing, logging, startup/shutdown; preparation reported separately",
            ),
        )
    out = summary(p, ready, routes)
    out["run_totals"] = jread(OUT / "RUN_TOTALS.json")
    out["source_files"] = {
        str(OUT / f): sha(OUT / f)
        for f in [
            "ROOTS.json",
            "READY.json",
            "ROUTE.json",
            "calibration.jsonl",
            "heldout.jsonl",
            "games.jsonl",
            "RUN_TOTALS.json",
            "server_lifetimes.jsonl",
        ]
    }
    jwrite(OUT / "SUMMARY.json", out)
    jwrite(D / "COST151_RESULTS.json", out)
    print(
        "COMPLETE",
        json.dumps({k: out[k] for k in ["calibration", "heldout", "games"]}),
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--approved-plan-sha")
    args = ap.parse_args()
    if args.plan:
        make_plan()
        return
    p = verify_plan(args.approved_plan_sha)
    if args.run and not args.approved_plan_sha:
        raise RuntimeError("--run requires exact approved plan SHA")
    ready = prepare(p)
    print("READY", sha(OUT / "READY.json"), flush=True)
    if args.run:
        run(p, ready)


if __name__ == "__main__":
    main()
