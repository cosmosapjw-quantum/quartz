#!/usr/bin/env python3
"""Origin152 frozen external-engine and specialist-policy panel.

Protocols adapted from external151.py; historical sources/assets remain immutable.
Fresh rule-only openings, identical fitted M weights for both native arms, one worker.
No loss is assigned to a protocol failure, timeout, crash or censor."""

from pathlib import Path
import argparse, collections, concurrent.futures, functools, hashlib, json, os, random
import re, resource, select, subprocess, sys, time, traceback, math, shutil, datetime

ROOT = Path(__file__).resolve().parents[3]
D = Path(__file__).resolve().parent
RUN = ROOT.parent / "quartz_origin152_adaptive_memory_run_20261204"
OUT = RUN / "external152"
BIN = RUN / "mcts_demo152"
INVENTORY = json.loads((D / "INVENTORY152.json").read_text())
ENG = INVENTORY["asset_registry_checks"]
PY = ROOT / "venv/bin/python"
MODEL_SEED = 1525101
ARM_SEMANTICS = {
    "baseline": "baseline_PUCT152_history_exact",
    "adaptive": "adaptive152_eager_structural",
}
ASSET = ROOT.parent / "quartz_multigame_assets_20261130"
RAPFI_DIR = (
    ROOT.parent / "quartz_external_engines_20261120/rapfi_release_250615/unpacked"
)
RAPFI = RAPFI_DIR / "pbrain-rapfi-linux-clang-avx2"
ENV = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
for k in list(ENV):
    if k.startswith(
        ("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ14", "QUARTZ150_", "QUARTZ151_ARENA")
    ):
        ENV.pop(k)
LANE_ENGINE = {
    "tictactoe": "OpenSpiel",
    "chess": "Stockfish",
    "chess960": "Stockfish",
    "go5_cn": "GNU Go",
    "go9_cn": "GNU Go",
    "go9_jp": "GNU Go",
    "go13_cn": "GNU Go",
    "go13_jp": "GNU Go",
    "go19_cn": "GNU Go",
    "go19_jp": "GNU Go",
    "gomoku9": "Rapfi",
    "gomoku15_free": "Rapfi",
    "gomoku15_std": "Rapfi",
    "gomoku15_renju": "Rapfi",
    "rapfi15": "Rapfi",
    "gravity_connect4": "Pons",
    "hex5": "MoHex",
}
BLOCKED = {
    "gomoku7": "Native win4 differs from available Rapfi win5; separate NN7 matches cover this lane.",
    "gomoku15_omok": "No established matching Rapfi Omok rule contract.",
    "gomoku15_caro": "No established matching Rapfi Caro rule contract.",
    "go9_kr": "GNU Go Korean rule equivalence unresolved; no Japanese substitution.",
    "go13_kr": "GNU Go Korean rule equivalence unresolved; no Japanese substitution.",
    "go19_kr": "GNU Go Korean rule equivalence unresolved; no Japanese substitution.",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(p.suffix + ".tmp")
    q.write_text(json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + "\n")
    q.replace(p)


def event(p, x):
    with Path(p).open("a") as f:
        f.write(json.dumps(x, sort_keys=True, allow_nan=False) + "\n")


class RuleError(RuntimeError):
    pass


LIVE_LINES = []


class Lines:
    def __init__(self, argv, log, cwd=None):
        self.log = Path(log)
        self.err = self.log.with_suffix(self.log.suffix + ".stderr").open("wb")
        self.argv = list(map(str, argv))
        self.p = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            cwd=cwd or ROOT,
            env=ENV,
            bufsize=0,
        )
        self.buf = b""
        self.all = []
        self.maxrss_kib = 0
        LIVE_LINES.append(self)
        event(self.log, {"event": "spawn", "argv": self.argv, "pid": self.p.pid})

    def sample_rss(self):
        try:
            for row in Path(f"/proc/{self.p.pid}/status").read_text().splitlines():
                if row.startswith("VmHWM:"):
                    self.maxrss_kib = max(self.maxrss_kib, int(row.split()[1]))
        except (OSError, ValueError):
            pass

    def send(self, s):
        self.sample_rss()
        event(self.log, {"event": "send", "line": s})
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, deadline):
        while b"\n" not in self.buf:
            remain = deadline - time.monotonic()
            if remain <= 0:
                raise TimeoutError("engine reply timeout")
            ready, _, _ = select.select([self.p.stdout], [], [], min(remain, 1))
            if ready:
                b = os.read(self.p.stdout.fileno(), 65536)
                if not b:
                    raise RuntimeError(f"engine EOF, returncode={self.p.poll()}")
                self.buf += b
            elif self.p.poll() is not None:
                raise RuntimeError(f"engine exited {self.p.returncode}")
        x, self.buf = self.buf.split(b"\n", 1)
        s = x.rstrip(b"\r").decode(errors="replace")
        self.sample_rss()
        self.all.append(s)
        event(self.log, {"event": "receive", "line": s})
        return s

    def until(self, pred, deadline):
        out = []
        while True:
            s = self.line(deadline)
            out.append(s)
            if pred(s):
                return out

    def close(self, quit="quit"):
        if self.err.closed:
            return self.p.returncode
        self.sample_rss()
        if self.p.poll() is None:
            try:
                if quit is not None:
                    self.send(quit)
                self.p.stdin.close()
                self.p.wait(timeout=2)
            except Exception:
                self.p.kill()
                self.p.wait()
        self.err.close()
        event(
            self.log,
            {
                "event": "exit",
                "returncode": self.p.returncode,
                "peak_rss_kib_observed": self.maxrss_kib,
            },
        )
        if self in LIVE_LINES:
            LIVE_LINES.remove(self)
        return self.p.returncode


class Native:
    def __init__(self, log):
        self.p = Lines([BIN, "--state152"], log)
        self.state = None
        self.operations = []
        self.pending = None

    def req(self, obj, deadline):
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        if self.pending is not None:
            raise RuleError("previous native request unanswered")
        self.pending = obj
        self.p.send(json.dumps(obj, separators=(",", ":")))
        r = json.loads(self.p.line(deadline))
        self.pending = None
        r["client_request_wall_ns"] = time.perf_counter_ns() - wall
        r["client_process_cpu_ns"] = time.process_time_ns() - cpu
        self.operations.append({"cmd": obj["cmd"], "receipt": r})
        if not r.get("ok"):
            raise RuleError(r.get("error", r))
        return r

    def open(self, lane, history, deadline, features=False):
        self.state = self.req(
            dict(cmd="open", lane=lane, history=history, include_features=features),
            deadline,
        )
        return self.state

    def step(self, move_id, deadline):
        self.state = self.req(
            dict(
                cmd="step",
                session_id=self.state["session_id"],
                state_version=self.state["state_version"],
                move_id=move_id,
            ),
            deadline,
        )
        return self.state

    def search(self, arm, model, seed, deadline):
        r = self.req(
            dict(
                cmd="search",
                session_id=self.state["session_id"],
                state_version=self.state["state_version"],
                arm=arm,
                iters=16,
                seed=seed,
                model_path=str(model),
            ),
            deadline,
        )
        if r["history_digest"] != self.state["history_digest"]:
            raise RuleError("search mutated history")
        validate_search(r["search"], self.state, arm, model)
        return r["search"]

    def close(self):
        if self.state is not None and self.p.p.poll() is None and self.pending is None:
            try:
                self.req(
                    dict(cmd="close", session_id=self.state["session_id"]),
                    time.monotonic() + 2,
                )
            except Exception:
                pass
        self.p.close(None)


def typed(state, *, move_id=None, wire=None, policy_idx=None):
    found = [
        m
        for m in state["legal"]
        if (move_id is None or m["move_id"] == move_id)
        and (wire is None or m["wire"] == wire)
        and (policy_idx is None or m["policy_idx"] == policy_idx)
    ]
    if len(found) != 1:
        raise RuleError(
            f"typed action has{len(found)}matches: move={move_id},wire={wire},policy={policy_idx}"
        )
    return found[0]


def model_path(lane):
    return RUN / "learning152" / "models" / lane / str(MODEL_SEED) / "M.bin"


def coords(a, n, skip_i):
    if a == n * n:
        return "pass"
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ" if skip_i else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[a % n] + str(a // n + 1)


def parse_coord(text, n, skip_i):
    s = text.strip().lower()
    if s == "resign":
        return None
    if s == "pass":
        return n * n
    m = re.fullmatch(r"([a-z])(\d+)", s)
    if not m:
        raise RuleError(f"invalid coordinate {text!r}")
    letters = "abcdefghjklmnopqrstuvwxyz" if skip_i else "abcdefghijklmnopqrstuvwxyz"
    x = letters.index(m[1])
    y = int(m[2]) - 1
    if not (0 <= x < n and 0 <= y < n):
        raise RuleError("off-board coordinate")
    return y * n + x


class GTP:
    def __init__(self, engine, lane, log, deadline):
        self.engine = engine
        self.n = 5 if engine == "MoHex" else int(lane[2:].split("_")[0])
        self.i = 0
        if engine == "MoHex":
            argv = [ENG["mohex"]["path"]]
            cwd = OUT / "mohex_work"
            cwd.mkdir(exist_ok=True)
        else:
            rule = "--chinese-rules" if lane.endswith("_cn") else "--japanese-rules"
            argv = [
                ENG["gnugo"]["path"],
                "--mode",
                "gtp",
                rule,
                "--level",
                "1",
                "--seed",
                "1527901",
            ]
            cwd = OUT
        self.p = Lines(argv, log, cwd)
        for s in ["name", f"boardsize {self.n}", "clear_board"]:
            self.cmd(s, deadline)
        if engine == "MoHex":
            for s in [
                "param_mohex max_games 128",
                "param_mohex max_time 1",
                "param_mohex num_threads 1",
            ]:
                self.cmd(s, deadline)
        else:
            self.cmd("komi 7.5", deadline)

    def cmd(self, s, deadline):
        self.i += 1
        self.p.send(f"{self.i} {s}")
        lines = []
        while True:
            x = self.p.line(deadline)
            if x == "":
                break
            lines.append(x)
        raw = "\n".join(lines)
        prefix = "=" + str(self.i)
        if not raw.startswith(prefix):
            raise RuleError(f"GTP rejected {s}: {raw}")
        return raw[len(prefix) :].strip()

    def play(self, a, side, deadline):
        return self.cmd(
            f"play {'black' if side == 1 else 'white'} {coords(a, self.n, self.engine != 'MoHex')}",
            deadline,
        )

    def move(self, side, deadline):
        raw = self.cmd("genmove " + ("black" if side == 1 else "white"), deadline)
        return parse_coord(raw, self.n, self.engine != "MoHex"), {"raw": raw}

    def adjudicate(self, state, deadline):
        result = {
            "method": "GNU_Go_final_score",
            "engine_judgment_not_exact_oracle": True,
            "native_metadata": state["metadata"],
        }
        result["final_score"] = self.cmd("final_score", deadline)
        for flag in ["dead", "alive", "seki"]:
            try:
                result["final_status_" + flag] = self.cmd(
                    "final_status_list " + flag, deadline
                )
            except RuleError as e:
                result["final_status_" + flag] = {"unavailable": str(e)}
        try:
            result["showboard"] = self.cmd("showboard", deadline)
        except RuleError as e:
            result["showboard_unavailable"] = str(e)
        # Native and engine board agreement is checked where GNU exposes list_stones.
        try:
            if self.cmd("known_command list_stones", deadline).lower() == "true":
                observed = {}
                for color in ["black", "white"]:
                    observed[color] = sorted(
                        parse_coord(x, self.n, True)
                        for x in self.cmd("list_stones " + color, deadline).split()
                    )
                expected = {
                    "black": [
                        i for i, v in enumerate(state["metadata"]["board"]) if v == 1
                    ],
                    "white": [
                        i for i, v in enumerate(state["metadata"]["board"]) if v == 2
                    ],
                }
                result["board_agreement"] = observed == expected
                result["engine_stones"] = observed
                if observed != expected:
                    raise RuleError("GNU/native final board disagreement")
        except RuleError as e:
            if "disagreement" in str(e):
                raise
            result["board_check_unavailable"] = str(e)
        raw = result["final_score"]
        if raw == "0":
            margin = 0.0
        else:
            m = re.fullmatch(r"([BW])\+([0-9.]+)", raw)
            if not m:
                raise RuleError(f"unscored GNU final_score {raw}")
            margin = float(m[2]) * (1 if m[1] == "B" else -1)
        result["black_margin"] = margin
        result["outcome_first"] = int(margin > 0) - int(margin < 0)
        result["winner_agrees_native"] = (
            result["outcome_first"] == state["outcome_first"]
        )
        return result

    def close(self):
        return self.p.close()


class Fish:
    def __init__(self, lane, initial_fen, log, deadline):
        self.p = Lines([ENG["stockfish"]["path"]], log)
        self.fen = initial_fen
        self.moves = []
        self.p.send("uci")
        self.p.until(lambda s: s == "uciok", deadline)
        for s in [
            "setoption name Threads value 1",
            "setoption name Hash value 16",
            "setoption name UCI_Chess960 value "
            + ("true" if lane == "chess960" else "false"),
            "isready",
        ]:
            self.p.send(s)
        self.p.until(lambda s: s == "readyok", deadline)

    def move(self, deadline):
        self.p.send(
            "position fen "
            + self.fen
            + (" moves " + " ".join(self.moves) if self.moves else "")
        )
        self.p.send("go nodes 512")
        out = self.p.until(lambda s: s.startswith("bestmove "), deadline)
        return out[-1].split()[1], {"raw": out, "nodes_requested": 512}

    def close(self):
        return self.p.close()


class Rapfi:
    def __init__(self, lane, log, deadline):
        self.n = 9 if lane == "gomoku9" else 15
        self.rule = (
            1 if lane == "gomoku15_std" else 4 if lane == "gomoku15_renju" else 0
        )
        self.p = Lines([OUT / "rapfi_runtime" / RAPFI.name], log, OUT / "rapfi_runtime")
        self.model_reported = []
        self.p.send(f"START {self.n}")
        startup = self.p.until(
            lambda s: s.startswith("OK") or s.startswith("ERROR"), deadline
        )
        if startup[-1].startswith("ERROR"):
            raise RuleError("Rapfi startup " + startup[-1])
        for s in [
            f"INFO rule {self.rule}",
            "INFO timeout_turn 100",
            "INFO thread_num 1",
        ]:
            self.p.send(s)

    def move(self, history, deadline):
        side = len(history) % 2
        self.p.send("BOARD")
        for i, a in enumerate(history):
            self.p.send(f"{a % self.n},{a // self.n},{1 if i % 2 == side else 2}")
        self.p.send("DONE")
        out = self.p.until(
            lambda s: (
                bool(re.fullmatch(r"\d{1,2},\d{1,2}", s)) or s.startswith("ERROR")
            ),
            deadline,
        )
        if out[-1].startswith("ERROR"):
            raise RuleError("Rapfi " + out[-1])
        x, y = map(int, out[-1].split(","))
        if not (0 <= x < self.n and 0 <= y < self.n):
            raise RuleError("Rapfi off board")
        reports = [s for s in self.p.all if "load weight from" in s]
        self.model_reported = reports
        return y * self.n + x, {
            "raw": out,
            "requested_ms": 100,
            "requested_threads": 1,
            "weight_reports": reports,
            "rule": self.rule,
            "persistent_process": True,
        }

    def close(self):
        return self.p.close("END")


def pons_move(history, deadline, log):
    seq = "".join(str(a + 1) for a in history)
    argv = [ENG["c4solver"]["path"], "-a", "-b", ENG["7x6_small.book"]["path"]]
    begin = time.perf_counter_ns()
    p = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=ENV,
    )
    timed_out = False
    try:
        stdout, stderr = p.communicate(
            seq + "\n", timeout=min(6, max(0.01, deadline - time.monotonic()))
        )
    except subprocess.TimeoutExpired:
        timed_out = True
        p.kill()
        stdout, stderr = p.communicate()
    raw = {
        "argv": argv,
        "stdin": seq + "\n",
        "stdout": stdout,
        "stderr": stderr,
        "returncode": p.returncode,
        "timed_out": timed_out,
        "wall_ns": time.perf_counter_ns() - begin,
    }
    event(log, raw)
    if timed_out:
        raise TimeoutError(
            f"Pons query cap expired; actual returncode={p.returncode}; raw log={log}"
        )
    if p.returncode != 0:
        raise RuntimeError(f"Pons exited {p.returncode}")
    toks = stdout.strip().split()
    if len(toks) != 8 or toks[0] != seq:
        raise RuleError("Pons result shape/history mismatch")
    vals = list(map(int, toks[1:]))
    legal = [i for i, v in enumerate(vals) if v != -1000]
    if not legal:
        raise RuleError("Pons has no nonterminal move")
    best = max(legal, key=lambda i: (vals[i], -i))
    return best, {
        "distance_scores": vals,
        "best_wdl": int(vals[best] > 0) - int(vals[best] < 0),
        "exact_solver": True,
        "raw": raw,
    }


def spiel_game(lane):
    sys.path.insert(0, str(ASSET / "venv/lib/python3.12/site-packages"))
    import pyspiel

    return pyspiel.load_game(
        {
            "tictactoe": "tic_tac_toe",
            "gravity_connect4": "connect_four",
            "hex5": "hex(board_size=5,swap=False)",
        }[lane]
    )


def ttt_best(s):
    cache = {}

    def f(t):
        if t.is_terminal():
            return int(t.returns()[0])
        key = str(t)
        if key in cache:
            return cache[key]
        vals = [f(t.child(a)) for a in t.legal_actions()]
        ans = max(vals) if t.current_player() == 0 else min(vals)
        cache[key] = ans
        return ans

    vals = {a: f(s.child(a)) for a in s.legal_actions()}
    best = (
        max(vals, key=lambda a: (vals[a], -a))
        if s.current_player() == 0
        else min(vals, key=lambda a: (vals[a], a))
    )
    return best, {"exact_minimax_first_values": vals, "evaluated_states": len(cache)}


def check_referee(ref, state):
    if ref.history() != state["history"]:
        raise RuleError("OpenSpiel/native transcript disagreement")
    if ref.is_terminal() != state["terminal"]:
        raise RuleError("OpenSpiel/native terminal disagreement")
    if state["terminal"]:
        if ref.returns()[0] != state["outcome_first"]:
            raise RuleError("OpenSpiel/native outcome disagreement")
    elif (1 if ref.current_player() == 0 else -1) != state["current_player"]:
        raise RuleError("OpenSpiel/native player disagreement")
    elif sorted(ref.legal_actions()) != sorted(m["move_id"] for m in state["legal"]):
        raise RuleError("OpenSpiel/native legal set disagreement")


# Origin152-only controller/model and provenance contract.
def fnv_bytes(raw):
    value = 0xCBF29CE484222325
    for byte in raw:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return format(value, "016x")


def transcript_digest(config, history):
    return fnv_bytes(
        json.dumps(
            {"config": config, "typed_history": history},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
    )


@functools.lru_cache(maxsize=32)
def model_fingerprint(path):
    raw = Path(path).read_bytes()
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "fnv1a64": fnv_bytes(raw),
        "bytes": len(raw),
    }


def validate_search(sr, state, arm, model):
    fp = model_fingerprint(str(model))
    required = {
        "arm_semantics": ARM_SEMANTICS[arm],
        "requested_iters": 16,
        "model_path": str(model),
        "model_bytes": fp["bytes"],
        "model_digest": fp["fnv1a64"],
        "model_digest_kind": "fnv1a64_noncryptographic_bytes_index",
    }
    for key, value in required.items():
        if sr.get(key) != value:
            raise RuleError(f"native search {key}: {sr.get(key)!r} != {value!r}")
    if sr["work_tokens_used"] != sr["iterations"] + sr["revalidation_forwards"]:
        raise RuleError("native work-token accounting")
    if not 0 <= sr["work_tokens_used"] <= 16 or not 0 <= sr["evaluator_calls"] <= 17:
        raise RuleError("native exceeded frozen budget")
    if sr.get("n_actions") != state.get("n_actions"):
        raise RuleError("native action-space changed")
    if sr.get("memory", {}).get("stale_evaluator_hits", 0) != 0:
        raise RuleError("stale evaluator consumed")
    chosen = sr.get("chosen")
    if chosen is None or chosen != typed(state, move_id=chosen["move_id"]):
        raise RuleError("chosen descriptor not exact typed legal action")


def opening_depth(lane):
    return (
        10 if lane == "gravity_connect4" else 2 if lane in ("hex5", "tictactoe") else 4
    )


def cells():
    out = []
    configs = [(lane, engine, "core") for lane, engine in LANE_ENGINE.items()]
    configs += [
        ("gomoku7", "NN7_X1_policy", "specialist"),
        ("rapfi15", "Rapfi_NNUE_policy", "specialist"),
    ]
    for ix, (lane, engine, panel) in enumerate(configs):
        for own_first in (True, False):
            for arm in ("baseline", "adaptive"):
                cap = (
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
                out.append(
                    dict(
                        id=f"{panel}_{lane}_{'first' if own_first else 'second'}_{arm}",
                        lane=lane,
                        engine=engine,
                        panel=panel,
                        own_first=own_first,
                        arm=arm,
                        seed=1527201 + ix * 17,
                        max_plies=cap,
                        wall_seconds=120,
                        native_cap=16,
                    )
                )
    return out


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise RuntimeError(f"immutable artifact differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def static_spec():
    return dict(
        schema="quartz_origin152_external_spec_v1",
        cells=cells(),
        core_games=68,
        specialist_games_target=8,
        native_arms=ARM_SEMANTICS,
        native_model_seed=MODEL_SEED,
        native_model_arm="M",
        model_scope="Same actually fitted M first-seed bytes for both native arms; missing/invalid fit is blocked.",
        opening_seed=1527101,
        opening_seed_stride=17,
        opening_attempts_max=256,
        opening_depths={
            lane: opening_depth(lane) for lane in list(LANE_ENGINE) + ["gomoku7"]
        },
        opening_rule="Uniform shuffle of typed legal non-pass moves, accept first nonterminal extension; reject opening keys overlapping any learning split. No model/evaluator/search/outcome selection.",
        budgets=dict(
            native_work_tokens=16,
            native_threads=1,
            Stockfish_nodes=512,
            GNU_level=1,
            Rapfi_ms=100,
            Rapfi_threads=1,
            MoHex_max_games=128,
            MoHex_max_time_s=1,
            Pons_query_s=6,
            game_wall_seconds=120,
        ),
        specialist_rules={
            "NN7_X1_policy": "gomoku7 win4, original X1 engine_nohistory_all8 encoder; masked policy argmax, NN-only/no-search",
            "Rapfi_NNUE_policy": "freestyle15 mix9svq --quartz-eval exact board reconstruction and side check; masked policy argmax, NN-only/no-search",
        },
        max_workers=1,
        core_blockers=BLOCKED,
        scoring={
            "Go": "GNU final_score primary engine judgment; retain native score, board parity, dead/alive/seki and disagreement flag",
            "TTT_C4_Hex": "OpenSpiel full transcript/legal/player/terminal/outcome parity plus native terminal",
            "Chess_Gomoku": "Native typed legal state and terminal outcome; invalid opponent action is unscored",
            "failure": "timeout/crash/invalid protocol/ply censor => null, never loss",
            "opening_conversion": "Record external_move_count/external_search_count; wins before opponent search separate from searched-opponent wins",
        },
        interpretation="Conditional finite-budget opponent panel; heterogeneous engine budgets do not establish equal compute or broad strength.",
    )


def prepare_spec():
    s = static_spec()
    write_once(OUT / "SPEC.json", s)
    write_once(D / "EXTERNAL_SPEC152.json", s)
    return s


def verify_locks(locks):
    for name, digest in locks.items():
        if not Path(name).is_file() or sha(name) != digest:
            raise RuntimeError(f"frozen input changed: {name}")


def opening_panel_sha256(plan):
    data = {"openings": plan["openings"], "opening_evidence": plan["opening_evidence"]}
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def active_source_binding(plan):
    source = str(Path(__file__).resolve())
    original = plan["locks"][source]
    amendment_path = OUT / "SOURCE_BINDING_AMENDMENT02.json"
    if not amendment_path.exists():
        amendment_path = OUT / "SOURCE_BINDING_AMENDMENT01.json"
    result = dict(source_path=source, source_sha256=original, amendment_sha256=None)
    if not amendment_path.exists():
        return result
    amendment = json.loads(amendment_path.read_text())
    if amendment["original_plan_sha256"] != sha(OUT / "PLAN.json"):
        raise RuleError("source amendment original plan mismatch")
    if amendment["opening_panel_sha256"] != opening_panel_sha256(plan):
        raise RuleError("source amendment must preserve exact frozen opening panel")
    if sha(amendment["original_plan_snapshot"]) != amendment["original_plan_sha256"]:
        raise RuleError("source amendment prior plan snapshot mismatch")
    changes = amendment["changes"]
    if (
        len(changes) != 1
        or changes[0]["path"] != source
        or changes[0]["before_sha256"] != original
    ):
        raise RuleError("source amendment may change only the external driver binding")
    change = changes[0]
    if sha(change["before_snapshot"]) != original:
        raise RuleError("source amendment prior source snapshot mismatch")
    result.update(
        source_sha256=change["after_sha256"], amendment_sha256=sha(amendment_path)
    )
    dependency_path = OUT / "DEPENDENCY_BINDING_AMENDMENT01.json"
    if dependency_path.exists():
        dependency = json.loads(dependency_path.read_text())
        helper = str(D / "learning152.py")
        if (
            dependency["path"] != helper
            or dependency["before_sha256"] != plan["locks"][helper]
        ):
            raise RuleError(
                "dependency amendment may bind only the frozen learning helper"
            )
        if dependency["original_plan_sha256"] != sha(OUT / "PLAN.json") or dependency[
            "opening_panel_sha256"
        ] != opening_panel_sha256(plan):
            raise RuleError("dependency amendment must preserve plan/openings")
        if sha(dependency["before_snapshot"]) != dependency["before_sha256"]:
            raise RuleError("dependency original source snapshot mismatch")
        if (
            sha(dependency["comparison_receipt"])
            != dependency["comparison_receipt_sha256"]
        ):
            raise RuleError("dependency semantic comparison receipt mismatch")
        if sha(dependency["owner_amendment"]) != dependency["owner_amendment_sha256"]:
            raise RuleError("dependency owner amendment mismatch")
        result.update(
            dependency_locks={helper: dependency["after_sha256"]},
            dependency_amendment_sha256=sha(dependency_path),
        )
    return result


def verify_plan_locks(plan):
    binding = active_source_binding(plan)
    locks = dict(plan["locks"])
    locks[binding["source_path"]] = binding["source_sha256"]
    locks.update(binding.get("dependency_locks", {}))
    verify_locks(locks)
    return binding


def rapfi_runtime():
    target = OUT / "rapfi_runtime"
    target.mkdir(parents=True, exist_ok=True)
    sources = [
        RAPFI,
        RAPFI_DIR / "config.toml",
        RAPFI_DIR / "model210901.bin",
        *sorted(RAPFI_DIR.glob("mix9svq*.bin.lz4")),
    ]
    locks = {}
    for source in sources:
        dest = target / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
        if sha(dest) != sha(source):
            raise RuntimeError("Rapfi runtime copy identity mismatch")
        locks[str(dest)] = sha(dest)
    return locks


def alias_coverage():
    flags = set()
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("flags"):
            flags = set(line.split(":", 1)[1].split())
            break
    out = []
    for name, entry in INVENTORY["rapfi_release_variants"].items():
        if not name.startswith("pbrain"):
            continue
        required = (
            "avx512vnni"
            if "avx512vnni" in name
            else "avx512f"
            if "avx512" in name
            else "avx_vnni"
            if "avxvnni" in name
            else "avx2"
            if "avx2" in name
            else "sse2"
        )
        out.append(
            dict(
                name=name,
                path=entry["path"],
                sha256=sha(entry["path"]),
                selected=name == RAPFI.name,
                platform_supported="linux" in name,
                required_cpu_flag=required,
                isa_supported=required in flags,
                executable=os.access(entry["path"], os.X_OK),
                family="Rapfi",
                independent_family=False,
                execution_status="selected_for_protocol_and_matches"
                if name == RAPFI.name
                else "alias_inventory_only",
            )
        )
    return out


def learning_exclusions(lane):
    # Current152 helper only; historical orchestration is never imported.
    import learning152 as learn

    records = []
    for split in ("train", "calibration", "test", "play"):
        for row in learn.panel_roots(lane, split):
            state = row.get("state", row)
            keys = learn.root_keys(state)
            records.append(dict(split=split, keys=keys))
    return records, learn.root_keys


def overlaps(keys, excluded):
    return any(
        any(
            keys.get(k) is not None and keys.get(k) == r["keys"].get(k)
            for k in ("full", "feature", "semantic")
        )
        for r in excluded
    )


def prepare_plan():
    spec = prepare_spec()
    path = OUT / "PLAN.json"
    if path.exists():
        raise RuntimeError("PLAN already exists; preserve frozen opening plan")
    if not BIN.is_file():
        raise RuntimeError("state152 binary missing; wait for native C06 gate")
    panel_path = RUN / "learning152" / "PANEL152.json"
    if not panel_path.is_file():
        raise RuntimeError(
            "learning rule-only panel missing; disjointness cannot be frozen"
        )
    locks = {
        str(BIN): sha(BIN),
        str(Path(__file__).resolve()): sha(__file__),
        str(OUT / "SPEC.json"): sha(OUT / "SPEC.json"),
        str(panel_path): sha(panel_path),
        str(D / "learning152.py"): sha(D / "learning152.py"),
        str(D / "EXECUTION_CONTRACT152.json"): sha(D / "EXECUTION_CONTRACT152.json"),
    }
    for key in (
        "stockfish",
        "gnugo",
        "mohex",
        "c4solver",
        "7x6_small.book",
        "open_spiel_wheel",
        "NN7_X1",
        "pbrain-rapfi",
        "mix9svqfreestyle_bsmix.bin.lz4",
    ):
        p = ENG[key]["path"]
        digest = sha(p)
        if digest != ENG[key]["sha256"]:
            raise RuntimeError(f"inventory asset changed: {key}")
        locks[p] = digest
    locks.update(rapfi_runtime())
    for p in (
        RAPFI,
        RAPFI_DIR / "config.toml",
        RAPFI_DIR / "model210901.bin",
        *sorted(RAPFI_DIR.glob("mix9svq*.bin.lz4")),
    ):
        locks[str(p)] = sha(p)
    for p in (
        "src/mcts/state152.rs",
        "src/mcts/memory152.rs",
        "src/mcts/hetero139_nn.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
        "quartz/models_torch.py",
        "quartz/training_catalog.py",
        "quartz/game_adapters.py",
        "scripts/p2/exit_train.py",
    ):
        locks[str(ROOT / p)] = sha(ROOT / p)
    # Lock the actually imported OpenSpiel native module, not just its wheel archive.
    spiel_game("tictactoe")
    import pyspiel

    locks[str(Path(pyspiel.__file__))] = sha(pyspiel.__file__)
    openings = {}
    evidence = {}
    for ix, lane in enumerate(list(LANE_ENGINE) + ["gomoku7"]):
        excluded, key_fn = learning_exclusions(lane)
        seed = spec["opening_seed"] + ix * spec["opening_seed_stride"]
        rng = random.Random(seed)
        n = Native(OUT / f"prepare_{lane}.native.jsonl")
        selected = None
        try:
            deadline = time.monotonic() + 90
            for attempt in range(spec["opening_attempts_max"]):
                if n.state is not None:
                    n.req(dict(cmd="close", session_id=n.state["session_id"]), deadline)
                state = n.open(lane, [], deadline, features=True)
                history = []
                for _ in range(spec["opening_depths"][lane]):
                    choices = [
                        m for m in state["legal"] if m.get("wire", "").lower() != "pass"
                    ]
                    rng.shuffle(choices)
                    for move in choices:
                        trial = n.req(
                            dict(
                                cmd="open",
                                lane=lane,
                                history=history + [move["move_id"]],
                                include_features=True,
                            ),
                            deadline,
                        )
                        if not trial["terminal"]:
                            n.req(
                                dict(cmd="close", session_id=state["session_id"]),
                                deadline,
                            )
                            history.append(move["move_id"])
                            n.state = trial
                            state = trial
                            break
                        n.req(
                            dict(cmd="close", session_id=trial["session_id"]), deadline
                        )
                    else:
                        raise RuleError("no nonterminal opening extension")
                keys = key_fn(state)
                if not overlaps(keys, excluded):
                    selected = (history, state, keys, attempt)
                    break
            if selected is None:
                raise RuleError("nonterminal disjoint opening panel exhausted")
            history, state, keys, attempt = selected
            calls = sum(o["receipt"].get("evaluator_calls", 0) for o in n.operations)
            if calls != 0 or any(o["cmd"] == "search" for o in n.operations):
                raise RuleError("opening generator used evaluation")
            openings[lane] = history
            evidence[lane] = dict(
                seed=seed,
                depth_requested=spec["opening_depths"][lane],
                attempt=attempt,
                state=state,
                keys=keys,
                excluded_roots=len(excluded),
                physical_evaluator_calls=0,
                disjoint_full_feature_semantic=True,
                log=str(n.p.log),
            )
        finally:
            n.close()
    plan = dict(
        schema="quartz_origin152_external_plan_v1",
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        spec_sha256=sha(OUT / "SPEC.json"),
        cells=spec["cells"],
        planned_games=len(spec["cells"]),
        openings=openings,
        opening_evidence=evidence,
        locks=locks,
        rapfi_alias_coverage=alias_coverage(),
        blocked=BLOCKED,
        native_arms=ARM_SEMANTICS,
        model_bindings="BINDINGS.json created only after actual fresh fits",
    )
    write_once(path, plan)
    write_once(D / "EXTERNAL_PLAN152.json", plan)
    return plan


def check_fit(lane):
    model = model_path(lane)
    receipt = model.with_suffix(".fit.json")
    if not model.is_file() or not receipt.is_file():
        raise RuleError(f"missing fresh152 model/fit: {model}")
    fit = json.loads(receipt.read_text())
    fp = model_fingerprint(str(model))
    if sha(model) != fp["sha256"]:
        raise RuleError("fresh model mutated after first binding")
    if (
        fit.get("status") != "completed"
        or fit.get("lane") != lane
        or fit.get("seed") != MODEL_SEED
        or fit.get("arm") != "M"
    ):
        raise RuleError("fresh fit status/lane/seed/arm mismatch")
    if fit.get("steps") != 48 or fit.get("updates") != 48:
        raise RuleError("fresh fit update budget mismatch")
    if (
        fit.get("final_sha256") != fp["sha256"]
        or fit.get("initial_sha256") == fp["sha256"]
        or fit.get("model_alias_init")
    ):
        raise RuleError("fit bytes unchanged or final hash mismatched")
    if (
        not float(fit.get("parameter_delta_l2", 0)) > 0
        or not int(fit.get("changed_parameters", 0)) > 0
    ):
        raise RuleError("actual fit parameter update missing")
    if Path(fit.get("model_path", "")) != model:
        raise RuleError("fit model path mismatch")
    return dict(
        path=str(model),
        **fp,
        fit_receipt=str(receipt),
        fit_receipt_sha256=sha(receipt),
        fit_identity=fit.get("fit_identity"),
        initial_sha256=fit["initial_sha256"],
        updates=fit["updates"],
        parameter_delta_l2=fit["parameter_delta_l2"],
    )


def bind_models():
    plan = json.loads((OUT / "PLAN.json").read_text())
    verify_plan_locks(plan)
    models = {}
    blocked = {}
    for lane in plan["openings"]:
        try:
            models[lane] = check_fit(lane)
        except Exception as error:
            blocked[lane] = dict(classification="input_dependency", reason=str(error))
    binding = dict(
        schema="quartz_origin152_external_bindings_v1",
        plan_sha256=sha(OUT / "PLAN.json"),
        models=models,
        blocked=blocked,
        source_binding=active_source_binding(plan),
        selection="fixed final M seed1525101; both native arms same bytes",
    )
    write_once(OUT / "BINDINGS.json", binding)
    write_once(D / "EXTERNAL_BINDINGS152.json", binding)
    return binding


def verify_bindings(plan, binding):
    verify_plan_locks(plan)
    if binding["plan_sha256"] != sha(OUT / "PLAN.json"):
        raise RuntimeError("bound plan identity mismatch")
    if binding["source_binding"] != active_source_binding(plan):
        raise RuntimeError("bound source amendment changed")
    for lane, entry in binding["models"].items():
        if entry != check_fit(lane):
            raise RuntimeError(f"bound actual fit changed: {lane}")


# Specialist opponents are explicitly evaluator-only. They never masquerade as
# another native state152 arm or as a newly trained152 specialist checkpoint.
def board_from_history(history, n):
    board = [0] * (n * n)
    for ply, action in enumerate(history):
        if not isinstance(action, int) or not 0 <= action < n * n or board[action] != 0:
            raise RuleError("specialist placement transcript invalid")
        board[action] = 1 if ply % 2 == 0 else 2
    return board


def specialist_board(state, n):
    expected_lane = "gomoku7" if n == 7 else "rapfi15"
    if state["lane"] != expected_lane or state["terminal"]:
        raise RuleError("specialist lane/terminal mismatch")
    if n == 7 and state["config"].get("win_length") != 4:
        raise RuleError("NN7 requires exact win4")
    if n == 15 and state["config"].get("rule") != "Freestyle":
        raise RuleError("NNUE requires exact Freestyle")
    board = board_from_history(state["history"], n)
    if board != state["metadata"].get("board_record"):
        raise RuleError("specialist native board_record/history mismatch")
    if state["current_player"] != (1 if len(state["history"]) % 2 == 0 else -1):
        raise RuleError("specialist native player/history mismatch")
    return board


def parse_nnue(raw, request_id, board, side):
    tokens = raw.split()
    if len(tokens) != 232 or tokens[0] != "QZ_RESULT":
        raise RuleError("NNUE bridge shape")
    if (
        int(tokens[1]) != request_id
        or int(tokens[2]) != sum(x != 0 for x in board)
        or int(tokens[3]) != side
    ):
        raise RuleError("NNUE bridge identity/ply/player mismatch")
    values = list(map(float, tokens[4:]))
    wdl = values[:3]
    policy = values[3:]
    if any(not math.isfinite(x) or x < 0 for x in values):
        raise RuleError("NNUE bridge nonfinite/negative distribution")
    if abs(sum(wdl) - 1) > 1e-5 or abs(sum(policy) - 1) > 1e-5:
        raise RuleError("NNUE bridge unnormalized distribution")
    if any(policy[i] != 0 for i, value in enumerate(board) if value != 0):
        raise RuleError("NNUE bridge occupied policy mass")
    return dict(
        win=wdl[0], loss=wdl[1], draw=wdl[2], value=wdl[0] - wdl[1], policy=policy
    )


def masked_argmax(policy, legal):
    if not legal or any(
        not math.isfinite(float(policy[i])) or float(policy[i]) < 0 for i in legal
    ):
        raise RuleError("invalid specialist legal policy")
    if sum(float(policy[i]) for i in legal) <= 0:
        raise RuleError("zero specialist legal policy")
    return max(legal, key=lambda i: (float(policy[i]), -i))


class NNUEPolicy:
    def __init__(self, log, deadline):
        self.model = Path(ENG["mix9svqfreestyle_bsmix.bin.lz4"]["path"])
        self.seq = 0
        self.p = Lines(
            [ENG["pbrain-rapfi"]["path"], "--quartz-eval", self.model], log, OUT
        )
        startup = self.p.until(lambda line: not line.startswith("MESSAGE "), deadline)[
            -1
        ]
        if startup != "QZ_READY 250615 mix9svq freestyle15":
            raise RuleError("NNUE bridge handshake mismatch")

    def move(self, state, deadline):
        if state["lane"] != "rapfi15" or state["terminal"]:
            raise RuleError("NNUE bridge only nonterminal freestyle15")
        board = specialist_board(state, 15)
        self.seq += 1
        self.p.send(f"EVAL {self.seq} " + "".join(map(str, board)))
        raw = self.p.until(lambda line: not line.startswith("MESSAGE "), deadline)[-1]
        result = parse_nnue(raw, self.seq, board, state["current_player"])
        legal = [m["move_id"] for m in state["legal"]]
        if sorted(legal) != [i for i, v in enumerate(board) if v == 0]:
            raise RuleError("NNUE full freestyle legal set mismatch")
        chosen = masked_argmax(result["policy"], legal)
        return chosen, dict(
            method="NN-only/no-search",
            model_path=str(self.model),
            model_sha256=sha(self.model),
            physical_nn_rows=1,
            search_calls=0,
            full_native_history=state["history"],
            history_digest=state["history_digest"],
            native_board_equal=True,
            board_encoding="0 empty,1 black,2 white; row-major15",
            encoding_contract="absolute board and current player; canonical placement order is evaluator-internal",
            raw=raw,
            **result,
        )

    def close(self):
        return self.p.close("QUIT")


class NN7Policy:
    def __init__(self, log, deadline):
        self.model = Path(ENG["NN7_X1"]["path"])
        self.seq = 0
        self.p = Lines([PY, Path(__file__).resolve(), "--nn7-server", self.model], log)
        ready = json.loads(self.p.line(deadline))
        if ready.get("ready") != "NN7_gomoku7_win4_policy" or ready.get(
            "model_sha256"
        ) != sha(self.model):
            raise RuleError("NN7 specialist handshake identity")

    def move(self, state, deadline):
        if state["lane"] != "gomoku7" or state["terminal"]:
            raise RuleError("NN7 specialist wrong rules or terminal")
        self.seq += 1
        self.p.send(json.dumps(dict(id=self.seq, state=state), separators=(",", ":")))
        result = json.loads(self.p.line(deadline))
        if (
            not result.get("ok")
            or result.get("id") != self.seq
            or result.get("history_digest") != state["history_digest"]
        ):
            raise RuleError(f"NN7 specialist response identity: {result}")
        if result.get("model_sha256") != sha(self.model):
            raise RuleError("NN7 specialist weights changed")
        chosen = masked_argmax(result["policy"], [m["move_id"] for m in state["legal"]])
        return chosen, result

    def close(self):
        return self.p.close("QUIT")


def serve_nn7(path):
    # Pure inference over original immutable X1 bytes. No learner entry point runs.
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    from quartz.models_torch import AlphaZeroNet
    from quartz.training_catalog import GAME_CONFIGS
    from quartz.game_adapters import GomokuGameAdapter

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    fingerprint = sha(path)
    if fingerprint != ENG["NN7_X1"]["sha256"]:
        raise RuleError("NN7 model inventory identity")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    weights = payload.get("model_state_dict", payload)
    cfg = dict(GAME_CONFIGS["gomoku7"])
    metadata = payload.get("cfg", {})
    for key in ("blocks", "filters", "vh", "ch", "board", "actions"):
        if key in metadata:
            cfg[key] = metadata[key]
    layers = {
        int(key.split(".")[1])
        for key in weights
        if key.startswith("tower.") and key.split(".")[1].isdigit()
    }
    if layers and "blocks" not in metadata:
        cfg["blocks"] = max(layers) + 1
    if (cfg["ch"], cfg["board"], cfg["actions"]) != (17, 7, 49):
        raise RuleError("NN7 architecture/rules incompatible")
    model = AlphaZeroNet(cfg)
    model.load_state_dict(weights, strict=True)
    model.eval()
    print(
        json.dumps(
            dict(
                ready="NN7_gomoku7_win4_policy",
                model_sha256=fingerprint,
                encoding="engine_nohistory_all8",
                method="NN-only/no-search",
                torch=torch.__version__,
            )
        ),
        flush=True,
    )
    for line in sys.stdin:
        if line.strip() == "QUIT":
            return
        req = json.loads(line)
        state = req["state"]
        wall = time.perf_counter_ns()
        cpu = time.process_time_ns()
        try:
            if state["lane"] != "gomoku7" or state["terminal"]:
                raise RuleError("NN7 rules/terminal contract")
            adapter = GomokuGameAdapter(7, 4, variant="gomoku7")
            for action in state["history"]:
                if adapter.is_terminal() or action not in adapter.legal_moves():
                    raise RuleError("NN7 independent history invalid")
                adapter.apply_move(action)
            board = [0 if v == 0 else 1 if v == 1 else 2 for v in adapter._board]
            if (
                adapter.is_terminal()
                or board != specialist_board(state, 7)
                or adapter._player != state["current_player"]
            ):
                raise RuleError("NN7 independent board/player/terminal mismatch")
            legal = adapter.legal_moves()
            if sorted(legal) != sorted(m["move_id"] for m in state["legal"]):
                raise RuleError("NN7 independent legal set mismatch")
            if (
                transcript_digest(state["config"], state["history"])
                != state["history_digest"]
            ):
                raise RuleError("NN7 transcript digest mismatch")
            array = np.asarray(adapter._board)
            enc = np.zeros((17, 49), dtype=np.float32)
            for t in range(8):
                enc[2 * t] = array == adapter._player
                enc[2 * t + 1] = (array != 0) & (array != adapter._player)
            if adapter._player == 1:
                enc[16] = 1.0
            with torch.inference_mode():
                logits, value = model(torch.from_numpy(enc.reshape(1, 17, 7, 7)))
                probs = torch.softmax(logits[0, legal], dim=0).tolist()
            policy = [0.0] * 49
            for action, prob in zip(legal, probs):
                policy[action] = prob
            if not math.isfinite(float(value.item())):
                raise RuleError("NN7 nonfinite value")
            result = dict(
                ok=True,
                id=req["id"],
                history_digest=state["history_digest"],
                full_native_history=state["history"],
                policy=policy,
                value=float(value.item()),
                model_path=str(path),
                model_sha256=fingerprint,
                encoding="engine_nohistory_all8",
                method="NN-only/no-search",
                physical_nn_rows=1,
                search_calls=0,
                independent_history_board_legal_player_parity=True,
                operation_wall_ns=time.perf_counter_ns() - wall,
                operation_process_cpu_ns=time.process_time_ns() - cpu,
            )
        except Exception as error:
            result = dict(ok=False, id=req.get("id"), error=repr(error))
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)


def probe_specialists():
    plan = json.loads((OUT / "PLAN.json").read_text())
    verify_plan_locks(plan)
    path = OUT / "SPECIALIST_PROBES.json"
    if path.exists():
        return json.loads(path.read_text())
    results = {}
    for engine, lane, cls in (
        ("NN7_X1_policy", "gomoku7", NN7Policy),
        ("Rapfi_NNUE_policy", "rapfi15", NNUEPolicy),
    ):
        native = None
        opponent = None
        record = dict(engine=engine, lane=lane, status="RUNNING", new_games=0)
        try:
            deadline = time.monotonic() + 60
            native = Native(OUT / f"probe_{engine}.native.jsonl")
            state = native.open(lane, plan["openings"][lane], deadline)
            opponent = cls(OUT / f"probe_{engine}.jsonl", deadline)
            action, receipt = opponent.move(state, deadline)
            typed(state, move_id=action)
            record.update(status="READY", action=action, receipt=receipt)
        except Exception as error:
            record.update(
                status="BLOCKED_ROUTE",
                classification="protocol_or_environment",
                error=repr(error),
                traceback=traceback.format_exc(),
            )
        finally:
            if opponent is not None:
                record["exitcode"] = opponent.close()
                if record["exitcode"] != 0:
                    record.update(
                        status="BLOCKED_ROUTE", error="specialist process exit nonzero"
                    )
            if native is not None:
                native.close()
                record["native_exitcode"] = native.p.p.returncode
            leftover = []
            for proc in tuple(LIVE_LINES):
                leftover.append(dict(argv=proc.argv, exitcode=proc.close(None)))
            if leftover:
                record["constructor_cleanup"] = leftover
        results[engine] = record
    result = dict(
        schema="quartz_origin152_specialist_probes_v1",
        plan_sha256=sha(OUT / "PLAN.json"),
        results=results,
    )
    write_once(path, result)
    write_once(D / "EXTERNAL_SPECIALIST_PROBES152.json", result)
    return result


def count_answered_evaluations(operations, pending):
    """Known completed counts and genuinely unknown answered/in-flight searches."""
    known = unknown = 0
    for operation in operations:
        if operation["cmd"] != "search":
            continue
        search = operation["receipt"].get("search")
        value = search.get("evaluator_calls") if isinstance(search, dict) else None
        if type(value) is int and value >= 0:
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
        physical_evaluator_calls=known,
        physical_evaluator_calls_complete=not (unknown or inflight),
        physical_evaluator_calls_scope="known nonnegative completed search counts; missing answered counts or in-flight search unknown",
    )


def finalize_counts(record):
    moves = record["moves"]
    record["native_move_count"] = sum(m["native_turn"] for m in moves)
    record["external_move_count"] = sum(not m["native_turn"] for m in moves)
    record["external_nn_rows"] = sum(
        m["receipt"].get("physical_nn_rows", 0) for m in moves if not m["native_turn"]
    )
    won = record["native_wdl"] == 1
    record["zero_external_move_win"] = bool(won and record["external_move_count"] == 0)
    record["zero_opponent_search_win"] = (
        bool(won and record.get("external_search_count", 0) == 0)
        if record["cell"]["panel"] == "core"
        else None
    )
    record["win_after_opponent_search"] = (
        bool(won and record.get("external_search_count", 0) > 0)
        if record["cell"]["panel"] == "core"
        else None
    )
    return record


def run_one(cell):
    plan = json.loads((OUT / "PLAN.json").read_text())
    binding = json.loads((OUT / "BINDINGS.json").read_text())
    probes = json.loads((OUT / "SPECIALIST_PROBES.json").read_text())
    c = cell
    lane = c["lane"]
    engine = c["engine"]
    path = OUT / (c["id"] + ".json")
    if path.exists():
        raise RuntimeError(f"refusing duplicate game {c['id']}")
    wall = time.monotonic()
    deadline = wall + c["wall_seconds"]
    cpu = time.process_time_ns()
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    bound = binding["models"].get(lane)
    r = dict(
        schema="quartz_origin152_external_game_v1",
        cell=c,
        plan_sha256=sha(OUT / "PLAN.json"),
        binding_sha256=sha(OUT / "BINDINGS.json"),
        source_binding=binding["source_binding"],
        binary_sha256=plan["locks"][str(BIN)],
        model_path=str(model_path(lane)),
        model_sha256=bound["sha256"] if bound else None,
        fit_receipt_sha256=bound["fit_receipt_sha256"] if bound else None,
        status="RUNNING",
        native_wdl=None,
        moves=[],
        opening=plan["openings"][lane],
        opening_replay_history=[],
        opening_replay_completed=False,
        source_commit=plan["source_commit"],
        external_decision_attempts=0,
        external_decision_count=0,
        external_search_attempts=0,
        external_search_count=0,
    )
    native = None
    opponent = None
    ref = None
    try:
        if bound is None:
            r.update(
                status="BLOCKED_MODEL",
                error=binding["blocked"].get(lane),
                classification="input_dependency",
            )
        elif (
            c["panel"] == "specialist"
            and probes["results"][engine]["status"] != "READY"
        ):
            r.update(
                status="BLOCKED_ROUTE",
                error=probes["results"][engine],
                classification="protocol_or_environment",
            )
        else:
            if sha(model_path(lane)) != bound["sha256"]:
                raise RuleError("actual native model changed after binding")
            native = Native(OUT / (c["id"] + ".native.jsonl"))
            initial = native.open(lane, [], deadline)
            initial_fen = initial.get("metadata", {}).get("fen")
            history = []
            wire_history = []
            if lane in ("tictactoe", "gravity_connect4", "hex5"):
                ref = spiel_game(lane).new_initial_state()
                check_referee(ref, native.state)
            for action in plan["openings"][lane]:
                descriptor = typed(native.state, move_id=action)
                wire_history.append(descriptor["wire"])
                if ref is not None:
                    if action not in ref.legal_actions():
                        raise RuleError("opening illegal in OpenSpiel")
                    ref.apply_action(action)
                native.step(action, deadline)
                history.append(action)
                r["opening_replay_history"] = history[:]
                if ref is not None:
                    check_referee(ref, native.state)
            r["opening_replay_completed"] = True
            if native.state["terminal"]:
                raise RuleError("frozen opening unexpectedly terminal")
            if (
                native.state["history_digest"]
                != plan["opening_evidence"][lane]["state"]["history_digest"]
            ):
                raise RuleError("frozen opening replay identity")
            if engine in ("GNU Go", "MoHex"):
                opponent = GTP(engine, lane, OUT / (c["id"] + ".gtp.jsonl"), deadline)
                for i, action in enumerate(history):
                    opponent.play(action, 1 if i % 2 == 0 else -1, deadline)
            elif engine == "Stockfish":
                opponent = Fish(
                    lane, initial_fen, OUT / (c["id"] + ".uci.jsonl"), deadline
                )
                opponent.moves = wire_history[:]
            elif engine == "Rapfi":
                opponent = Rapfi(lane, OUT / (c["id"] + ".rapfi.jsonl"), deadline)
            elif engine == "NN7_X1_policy":
                opponent = NN7Policy(OUT / (c["id"] + ".nn7.jsonl"), deadline)
            elif engine == "Rapfi_NNUE_policy":
                opponent = NNUEPolicy(OUT / (c["id"] + ".nnue.jsonl"), deadline)
            own_sign = 1 if c["own_first"] else -1
            r["native_player_sign"] = own_sign
            r["initial_fen"] = initial_fen
            for ply in range(c["max_plies"]):
                if native.state["terminal"]:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("game wall cap")
                state = native.state
                side = state["current_player"]
                own = side == own_sign
                if own:
                    sr = native.search(
                        c["arm"],
                        model_path(lane),
                        c["seed"],
                        min(deadline, time.monotonic() + 30),
                    )
                    move = typed(state, move_id=sr["chosen"]["move_id"])
                    receipt = {"native_search": sr}
                else:
                    r["external_decision_attempts"] += 1
                    if c["panel"] == "core":
                        r["external_search_attempts"] += 1
                    if engine in ("GNU Go", "MoHex"):
                        action, receipt = opponent.move(side, deadline)
                        if action is None:
                            r["external_decision_count"] += 1
                            r["external_search_count"] += 1
                            r.update(
                                status="EXTERNAL_RESIGNATION",
                                native_wdl=1.0,
                                resignation_player=side,
                                resignation_receipt=receipt,
                            )
                            break
                        move = typed(state, move_id=action)
                    elif engine == "Stockfish":
                        wire, receipt = opponent.move(deadline)
                        if wire in ("(none)", "0000"):
                            raise RuleError(
                                "Stockfish no move while native nonterminal"
                            )
                        move = typed(state, wire=wire)
                    elif engine == "Rapfi":
                        action, receipt = opponent.move(history, deadline)
                        move = typed(state, move_id=action)
                    elif engine == "Pons":
                        action, receipt = pons_move(
                            history, deadline, OUT / (c["id"] + ".pons.jsonl")
                        )
                        move = typed(state, move_id=action)
                        if sorted(
                            i
                            for i, value in enumerate(receipt["distance_scores"])
                            if value != -1000
                        ) != sorted(m["move_id"] for m in state["legal"]):
                            raise RuleError("Pons/native legal columns disagree")
                    elif engine in ("NN7_X1_policy", "Rapfi_NNUE_policy"):
                        action, receipt = opponent.move(state, deadline)
                        move = typed(state, move_id=action)
                    elif engine == "OpenSpiel":
                        action, receipt = ttt_best(ref)
                        move = typed(state, move_id=action)
                    else:
                        raise RuleError("unknown frozen opponent")
                    r["external_decision_count"] += 1
                    if c["panel"] == "core":
                        r["external_search_count"] += 1
                if own and engine in ("GNU Go", "MoHex"):
                    opponent.play(move["move_id"], side, deadline)
                if engine == "Stockfish":
                    opponent.moves.append(move["wire"])
                if ref is not None:
                    if move["move_id"] not in ref.legal_actions():
                        raise RuleError("move illegal in OpenSpiel")
                    ref.apply_action(move["move_id"])
                next_state = native.step(move["move_id"], deadline)
                history.append(move["move_id"])
                wire_history.append(move["wire"])
                # Commit ledger before referee checking so an observed disagreement
                # retains the actual played action and complete native transcript.
                r["moves"].append(
                    dict(
                        ply=len(history) - 1,
                        player=side,
                        native_turn=own,
                        before_history_digest=state["history_digest"],
                        action=move,
                        receipt=receipt,
                        after=next_state,
                    )
                )
                if ref is not None:
                    check_referee(ref, next_state)
            r["history"] = history
            r["history_wire"] = wire_history
            r["final_native_state"] = native.state
            if r["status"] == "RUNNING":
                if not native.state["terminal"]:
                    r["status"] = "CENSORED_PLY"
                elif native.state["metadata"].get("japanese_cycle_void"):
                    r["status"] = "NATIVE_JAPANESE_CYCLE_VOID"
                elif engine == "GNU Go":
                    adj = opponent.adjudicate(native.state, deadline)
                    r["adjudication"] = adj
                    if adj.get("board_agreement") is not True:
                        raise RuleError("GNU terminal board parity unavailable")
                    r.update(
                        status="TERMINAL_GNU_ADJUDICATED",
                        native_wdl=adj["outcome_first"] * own_sign,
                        native_raw_wdl=native.state["outcome_first"] * own_sign,
                        score_disagreement=not adj["winner_agrees_native"],
                    )
                else:
                    r["status"] = (
                        "TERMINAL_NATIVE_AND_OPENSPIEL"
                        if ref is not None
                        else "TERMINAL_NATIVE"
                    )
                    r["native_wdl"] = native.state["outcome_first"] * own_sign
                    if ref is not None:
                        r["referee"] = dict(
                            engine="OpenSpiel",
                            terminal=ref.is_terminal(),
                            returns=ref.returns(),
                            full_transcript_legal_player_agreed=True,
                        )
    except (TimeoutError, subprocess.TimeoutExpired) as error:
        r.update(
            status="CENSORED_WALL",
            native_wdl=None,
            error=str(error),
            classification="runtime_budget",
        )
    except RuleError as error:
        r.update(
            status="RULE_INCOMPATIBLE",
            native_wdl=None,
            error=str(error),
            classification="protocol_or_rule_contract",
        )
    except BaseException as error:
        r.update(
            status="EXECUTION_FAILED",
            native_wdl=None,
            error=repr(error),
            traceback=traceback.format_exc(),
            classification="runtime_or_implementation",
        )
    finally:
        if native is not None:
            r["native_operations"] = native.operations
            r["unreceipted_native_request"] = native.pending
            r.setdefault("final_native_state", native.state)
            if native.state is not None:
                r.setdefault("history", native.state.get("history", []))
            try:
                native.close()
            except Exception as error:
                r["native_close_error"] = str(error)
            r["native_exitcode"] = native.p.p.returncode
            r["native_peak_rss_kib_observed"] = native.p.maxrss_kib
        if opponent is not None:
            try:
                r["external_exitcode"] = opponent.close()
            except Exception as error:
                r["external_close_error"] = str(error)
            r["external_peak_rss_kib_observed"] = opponent.p.maxrss_kib
        orphaned = []
        for proc in tuple(LIVE_LINES):
            try:
                code = proc.close(None)
            except Exception as error:
                code = repr(error)
            orphaned.append(dict(argv=proc.argv, exitcode=code, pid=proc.p.pid))
        if orphaned:
            r["constructor_cleanup"] = orphaned
        abnormal = any(
            r.get(key) not in (None, 0)
            for key in ("native_exitcode", "external_exitcode")
        )
        if abnormal and r["native_wdl"] is not None:
            r.update(
                preclose_status=r["status"],
                preclose_wdl=r["native_wdl"],
                status="EXECUTION_FAILED",
                native_wdl=None,
                classification="nonzero_process_exit",
                error="nonzero native/opponent exit after score; unscored",
            )
        if native is not None:
            r["native_operation_process_cpu_ns"] = sum(
                o["receipt"].get("operation_process_cpu_ns", 0)
                for o in native.operations
            )
            r["native_operation_wall_ns"] = sum(
                o["receipt"].get("operation_wall_ns", 0) for o in native.operations
            )
        r.update(
            count_answered_evaluations(
                native.operations if native is not None else [],
                r.get("unreceipted_native_request"),
            )
        )
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        r["child_process_cpu_seconds"] = (after.ru_utime + after.ru_stime) - (
            child_before.ru_utime + child_before.ru_stime
        )
        r["child_ru_maxrss_running_max_kib"] = after.ru_maxrss
        r["rss_scope"] = (
            "per-child VmHWM sampled while alive; RUSAGE_CHILDREN max is runner-lifetime, not a sum or per-game delta"
        )
        r["runner_process_cpu_ns"] = time.process_time_ns() - cpu
        r["wall_seconds"] = time.monotonic() - wall
        finalize_counts(r)
        write_once(path, r)
    return dict(
        id=c["id"],
        status=r["status"],
        native_wdl=r["native_wdl"],
        external_move_count=r["external_move_count"],
        external_search_count=r["external_search_count"],
        path=str(path),
        sha256=sha(path),
    )


def tally(rows):
    counts = dict(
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
        value = row["native_wdl"]
        counts[
            "unscored" if value is None else {-1.0: "L", 0.0: "D", 1.0: "W"}[value]
        ] += 1
        counts["zero_opponent_search_wins"] += (
            row.get("zero_opponent_search_win") is True
        )
        counts["wins_after_opponent_search"] += (
            row.get("win_after_opponent_search") is True
        )
        counts["zero_external_move_wins"] += bool(row.get("zero_external_move_win"))
        counts["external_moves"] += row.get("external_move_count", 0)
        counts["external_searches"] += row.get("external_search_count", 0)
    counts["statuses"] = dict(collections.Counter(row["status"] for row in rows))
    return counts


def summarize(plan):
    receipts = []
    for cell in plan["cells"]:
        path = OUT / (cell["id"] + ".json")
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        receipts.append(
            dict(
                id=cell["id"],
                lane=cell["lane"],
                engine=cell["engine"],
                panel=cell["panel"],
                arm=cell["arm"],
                status=record["status"],
                native_wdl=record["native_wdl"],
                path=str(path),
                sha256=sha(path),
                score_disagreement=record.get("score_disagreement", False),
                **{
                    key: record.get(key)
                    for key in (
                        "external_move_count",
                        "external_search_count",
                        "zero_opponent_search_win",
                        "win_after_opponent_search",
                        "zero_external_move_win",
                    )
                },
            )
        )
    result = dict(
        schema="quartz_origin152_external_summary_v1",
        planned=len(plan["cells"]),
        executed=len(receipts),
        complete=len(receipts) == len(plan["cells"]),
        plan_path=str(OUT / "PLAN.json"),
        plan_sha256=sha(OUT / "PLAN.json"),
        totals=tally(receipts),
        by_panel={
            p: tally([r for r in receipts if r["panel"] == p])
            for p in ("core", "specialist")
        },
        by_engine={
            e: tally([r for r in receipts if r["engine"] == e])
            for e in sorted({r["engine"] for r in receipts})
        },
        by_arm={
            a: tally([r for r in receipts if r["arm"] == a]) for a in ARM_SEMANTICS
        },
        by_engine_arm={
            f"{e}/{a}": tally(
                [r for r in receipts if r["engine"] == e and r["arm"] == a]
            )
            for e in sorted({r["engine"] for r in receipts})
            for a in ARM_SEMANTICS
        },
        receipts=receipts,
        blocked=plan["blocked"],
        interpretation=static_spec()["interpretation"],
    )
    save(OUT / "SUMMARY.json", result)
    save(D / "EXTERNAL_EXECUTION152.json", result)
    return result


def audit():
    plan = json.loads((OUT / "PLAN.json").read_text())
    binding = json.loads((OUT / "BINDINGS.json").read_text())
    verify_bindings(plan, binding)
    rows = []
    errors = []
    for cell in plan["cells"]:
        path = OUT / (cell["id"] + ".json")
        issues = []
        if not path.is_file():
            errors.append(dict(id=cell["id"], issues=["planned receipt missing"]))
            continue
        r = json.loads(path.read_text())
        hist = list(r.get("opening_replay_history", []))
        bound = binding["models"].get(cell["lane"])

        def check(value, message):
            if not value:
                issues.append(message)

        check(r["cell"] == cell, "frozen cell identity")
        check(r["plan_sha256"] == sha(OUT / "PLAN.json"), "plan identity")
        check(r["binding_sha256"] == sha(OUT / "BINDINGS.json"), "binding identity")
        check(r["binary_sha256"] == plan["locks"][str(BIN)], "binary identity")
        check(
            r["model_sha256"] == (bound["sha256"] if bound else None),
            "fresh fitted M bytes",
        )
        operations = r.get("native_operations", [])
        for operation in operations:
            receipt = operation["receipt"]
            check(
                "operation_wall_ns" in receipt
                and "operation_process_cpu_ns" in receipt,
                "whole operation clocks",
            )
            if receipt.get("ok") and "history" in receipt:
                check(
                    receipt["history_digest"]
                    == transcript_digest(receipt["config"], receipt["history"]),
                    "independent typed transcript digest",
                )
                check(
                    receipt["state_version"] == len(receipt["history"]),
                    "typed history/version",
                )
            if operation["cmd"] == "search" and receipt.get("ok"):
                sr = receipt["search"]
                try:
                    validate_search(sr, receipt, cell["arm"], model_path(cell["lane"]))
                except Exception as error:
                    issues.append("search contract: " + str(error))
                check(
                    receipt["operation_wall_ns"] >= sr["wall_ns"],
                    "search wall nested in whole operation",
                )
                check(
                    receipt["operation_process_cpu_ns"] >= sr["process_cpu_ns"],
                    "search CPU nested in whole operation",
                )
        count_receipt = count_answered_evaluations(
            operations, r.get("unreceipted_native_request")
        )
        for key, value in count_receipt.items():
            check(r.get(key) == value, "physical evaluator accounting: " + key)
        check(
            r["source_binding"] == binding["source_binding"], "amended source binding"
        )
        ref = None
        if cell["lane"] in ("tictactoe", "gravity_connect4", "hex5"):
            ref = spiel_game(cell["lane"]).new_initial_state()
            for action in hist:
                if action not in ref.legal_actions():
                    issues.append("independent opening legality")
                    break
                ref.apply_action(action)
        for move in r["moves"]:
            hist.append(move["action"]["move_id"])
            after = move["after"]
            check(after["history"] == hist, "committed complete move transcript")
            check(
                after["history_digest"] == transcript_digest(after["config"], hist),
                "per-move transcript hash",
            )
            if move["native_turn"]:
                check(
                    move["receipt"]["native_search"]["chosen"] == move["action"],
                    "exact native selected descriptor",
                )
            elif cell["panel"] == "specialist":
                specialist = move["receipt"]
                check(
                    specialist["method"] == "NN-only/no-search"
                    and specialist["search_calls"] == 0,
                    "specialist no-search label",
                )
                expected = ENG[
                    "NN7_X1"
                    if cell["engine"] == "NN7_X1_policy"
                    else "mix9svqfreestyle_bsmix.bin.lz4"
                ]["sha256"]
                check(
                    specialist["model_sha256"] == expected,
                    "specialist exact weight identity",
                )
            if ref is not None:
                try:
                    ref.apply_action(move["action"]["move_id"])
                    check_referee(ref, after)
                except Exception as error:
                    issues.append("OpenSpiel full referee: " + str(error))
        final = r.get("final_native_state")
        if final is not None:
            check(r.get("history") == hist, "reported complete game history")
            check(final["history"] == hist, "final state/history parity")
        if r.get("opening_replay_completed"):
            check(
                r["opening_replay_history"] == plan["openings"][cell["lane"]],
                "full frozen opening replay",
            )
        if r["status"].startswith("TERMINAL"):
            check(final is not None and final["terminal"], "terminal outcome source")
            outcome = (
                r["adjudication"]["outcome_first"]
                if r["status"] == "TERMINAL_GNU_ADJUDICATED"
                else final["outcome_first"]
            )
            check(
                r["native_wdl"] == outcome * r["native_player_sign"],
                "WDL perspective/source",
            )
        elif r["status"] == "EXTERNAL_RESIGNATION":
            check(r["native_wdl"] == 1, "opponent resignation WDL")
        else:
            check(r["native_wdl"] is None, "failure/censor remains null")
        if r["native_wdl"] is not None:
            check(r.get("native_exitcode") == 0, "scored native exit zero")
            check(r.get("external_exitcode") in (None, 0), "scored opponent exit zero")
        if r["status"] == "TERMINAL_GNU_ADJUDICATED":
            check(
                r["adjudication"].get("board_agreement") is True,
                "GNU final board parity",
            )
            check(
                r["score_disagreement"] == (r["native_wdl"] != r["native_raw_wdl"]),
                "GNU/native disagreement flag",
            )
        expected_counts = finalize_counts(dict(r))
        for key in (
            "native_move_count",
            "external_move_count",
            "external_nn_rows",
            "zero_external_move_win",
            "zero_opponent_search_win",
            "win_after_opponent_search",
        ):
            check(r.get(key) == expected_counts[key], "accounting " + key)
        if issues:
            errors.append(dict(id=cell["id"], issues=issues))
        rows.append(
            dict(
                id=cell["id"], path=str(path), sha256=sha(path), integrity_issues=issues
            )
        )
    result = dict(
        schema="quartz_origin152_external_audit_v1",
        status="PASS_SCOPED" if not errors else "FAIL",
        planned=len(plan["cells"]),
        executed=len(rows),
        new_games=0,
        new_searches=0,
        errors=errors,
        receipts=rows,
        scope="Exact inputs, typed histories, budget/model receipts, referee/scoring/zero-opponent-search accounting; no strength generalization",
    )
    save(OUT / "AUDIT.json", result)
    save(D / "EXTERNAL_AUDIT152.json", result)
    return result


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    for name in (
        "spec",
        "plan",
        "bind",
        "probe-specialists",
        "run",
        "summarize",
        "audit",
    ):
        group.add_argument("--" + name, action="store_true")
    group.add_argument("--nn7-server", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cell", action="append")
    args = ap.parse_args()
    if args.nn7_server:
        serve_nn7(args.nn7_server)
        return
    if args.spec:
        print(json.dumps(dict(planned=len(prepare_spec()["cells"]), executed=0)))
        return
    if args.plan:
        print(json.dumps(dict(planned=prepare_plan()["planned_games"], executed=0)))
        return
    if args.bind:
        r = bind_models()
        print(json.dumps(dict(bound=len(r["models"]), blocked=r["blocked"])))
        return
    if args.probe_specialists:
        r = probe_specialists()
        print(json.dumps({k: v["status"] for k, v in r["results"].items()}))
        return
    plan = json.loads((OUT / "PLAN.json").read_text())
    if args.run:
        if args.workers != 1:
            raise RuntimeError("frozen contract permits exactly one external worker")
        binding = json.loads((OUT / "BINDINGS.json").read_text())
        verify_bindings(plan, binding)
        probes = json.loads((OUT / "SPECIALIST_PROBES.json").read_text())
        if probes["plan_sha256"] != sha(OUT / "PLAN.json"):
            raise RuntimeError("specialist probe plan identity")
        requested = set(args.cell or [c["id"] for c in plan["cells"]])
        unknown = requested - {c["id"] for c in plan["cells"]}
        if unknown:
            raise RuntimeError("unknown cell ids: " + repr(unknown))
        for cell in plan["cells"]:
            if cell["id"] in requested and not (OUT / (cell["id"] + ".json")).exists():
                print(json.dumps(run_one(cell)), flush=True)
        verify_bindings(plan, binding)
    if args.run or args.summarize:
        s = summarize(plan)
        print(
            json.dumps(
                {k: v for k, v in s.items() if k not in ("receipts", "by_engine_arm")}
            )
        )
        return
    if args.audit:
        a = audit()
        print(json.dumps({k: v for k, v in a.items() if k != "receipts"}))
        sys.exit(0 if a["status"] == "PASS_SCOPED" else 1)


if __name__ == "__main__":
    main()
