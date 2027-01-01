#!/usr/bin/env python3
"""Origin151 actual external matches through the typed history-owned native API."""

from pathlib import Path
import argparse, collections, concurrent.futures, functools, hashlib, json, os, random
import re, resource, select, subprocess, sys, time, traceback

ROOT = Path(__file__).resolve().parents[3]
D = Path(__file__).resolve().parent
RUN = ROOT.parent / "quartz_origin151_state_learning_run_20261204"
OUT = RUN / "external151"
BIN = RUN / "mcts_demo151"
ORUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
ENG = json.loads(
    (
        ROOT / "docs/research/quartz_origin150_direct_decision_20261204/ENGINES150.json"
    ).read_text()
)["external"]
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
        event(self.log, {"event": "spawn", "argv": self.argv, "pid": self.p.pid})

    def send(self, s):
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
        event(self.log, {"event": "exit", "returncode": self.p.returncode})
        return self.p.returncode


class Native:
    def __init__(self, log):
        self.p = Lines([BIN, "--state151"], log)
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
    return ORUN / "models" / lane / "1507" / "B.bin"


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
                "1517901",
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
        self.p = Lines([RAPFI], log, RAPFI_DIR)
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
    p = subprocess.run(
        argv,
        input=seq + "\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=min(6, max(0.01, deadline - time.monotonic())),
        env=ENV,
    )
    raw = {
        "argv": argv,
        "stdin": seq + "\n",
        "stdout": p.stdout,
        "stderr": p.stderr,
        "returncode": p.returncode,
        "wall_ns": time.perf_counter_ns() - begin,
    }
    event(log, raw)
    if p.returncode != 0:
        raise RuntimeError(f"Pons exited {p.returncode}")
    toks = p.stdout.strip().split()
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
    if ref.is_terminal() != state["terminal"]:
        raise RuleError("OpenSpiel/native terminal disagreement")
    if state["terminal"]:
        if ref.returns()[0] != state["outcome_first"]:
            raise RuleError("OpenSpiel/native outcome disagreement")
    elif sorted(ref.legal_actions()) != sorted(m["move_id"] for m in state["legal"]):
        raise RuleError("OpenSpiel/native legal set disagreement")


def cells():
    out = []
    for ix, (lane, engine) in enumerate(LANE_ENGINE.items()):
        for own_first in [True, False]:
            for arm in ["baseline", "candidate"]:
                out.append(
                    dict(
                        id=f"{lane}_{'first' if own_first else 'second'}_{arm}",
                        lane=lane,
                        engine=engine,
                        own_first=own_first,
                        arm=arm,
                        seed=1517201 + ix * 17,
                        max_plies=225 if lane.startswith(("gomoku", "rapfi")) else 120,
                        wall_seconds=120,
                        native_cap=16,
                    )
                )
    return out


def prepare_plan():
    if (OUT / "PLAN.json").exists():
        raise RuntimeError("PLAN already exists; preserve frozen plan")
    OUT.mkdir(parents=True, exist_ok=True)
    locks = {str(BIN): sha(BIN), str(Path(__file__)): sha(__file__)}
    for k in [
        "stockfish",
        "gnugo",
        "mohex",
        "c4solver",
        "7x6_small.book",
        "open_spiel_wheel",
    ]:
        locks[ENG[k]["path"]] = sha(ENG[k]["path"])
    for p in [
        RAPFI,
        RAPFI_DIR / "config.toml",
        *sorted(RAPFI_DIR.glob("mix9svq*.bin.lz4")),
    ]:
        locks[str(p)] = sha(p)
    for lane in LANE_ENGINE:
        locks[str(model_path(lane))] = sha(model_path(lane))
    source_files = [
        "src/game.rs",
        "src/mcts/state151.rs",
        "src/mcts/policy/tactical.rs",
        "src/games/go.rs",
        "src/games/chess.rs",
        "src/mcts/hetero139_nn.rs",
    ]
    for p in source_files:
        locks[str(ROOT / p)] = sha(ROOT / p)
    openings = {}
    opening_evidence = {}
    for ix, lane in enumerate(LANE_ENGINE):
        n = Native(OUT / f"prepare_{lane}.native.jsonl")
        try:
            deadline = time.monotonic() + 30
            state = n.open(lane, [], deadline)
            history = []
            # A declared nonterminal panel, generated before any model query or match.
            depth = (
                18
                if lane == "gravity_connect4"
                else 6
                if lane == "hex5"
                else 0
                if lane == "tictactoe"
                else 2
            )
            rng = random.Random(1517101 + ix * 17)
            while len(history) < depth:
                legal = state["legal"][:]
                rng.shuffle(legal)
                accepted = False
                for m in legal:
                    trial = n.req(
                        dict(cmd="open", lane=lane, history=history + [m["move_id"]]),
                        deadline,
                    )
                    if not trial["terminal"]:
                        n.req(
                            dict(cmd="close", session_id=state["session_id"]), deadline
                        )
                        n.state = trial
                        state = trial
                        history.append(m["move_id"])
                        accepted = True
                        break
                    n.req(dict(cmd="close", session_id=trial["session_id"]), deadline)
                if not accepted:
                    raise RuleError("no nonterminal opening extension")
            openings[lane] = history
            opening_evidence[lane] = {
                "seed": 1517101 + ix * 17,
                "depth_requested": depth,
                "state": state,
                "physical_evaluator_calls": sum(
                    x["receipt"].get("evaluator_calls", 0) for x in n.operations
                ),
            }
        finally:
            n.close()
    plan = dict(
        schema="quartz_origin151_external_plan_v1",
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        cells=cells(),
        planned_games=len(cells()),
        openings=openings,
        opening_evidence=opening_evidence,
        blocked=BLOCKED,
        locks=locks,
        model_scope="Frozen B1507 same SmallNet weights per lane/arm; learning effects tested in separate fresh native arenas.",
        native_arms={"baseline": "baseline_PUCT", "candidate": "full_meta23_transfer"},
        budgets={
            "native_iters": 16,
            "native_threads": 1,
            "Stockfish_nodes": 512,
            "GNU_level": 1,
            "Rapfi_ms": 100,
            "Rapfi_threads": 1,
            "MoHex_max_games": 128,
            "MoHex_max_time": 1,
            "Pons_query_seconds": 6,
            "game_wall_seconds": 120,
        },
        adjudication={
            "Go": "Predeclared GNU final_score primary; native raw scores and all dead/alive/seki responses retained; engine judgment not exact life/death.",
            "TTT_C4_Hex": "Native terminal plus independent OpenSpiel complete-history legal/terminal/outcome parity.",
            "Chess_Gomoku": "Native typed legal/terminal outcome; opponent rejects or illegal returns are incompatibility, not a loss.",
        },
        limitations=[
            "17 compatible configurations,6 unavailable matching external contracts;23 configurations are6 families.",
            "No equal-compute claim against differently budgeted external engines.",
            "Fresh panel is conditional on declared nonterminal openings; no selection by eventual game result.",
            "Full meta23 transfer is not historical NN7/A1 byte identity.",
            "All crashes,timeouts,ply-censors,score disagreement flags and raw engine output retained.",
        ],
    )
    save(OUT / "PLAN.json", plan)
    save(D / "EXTERNAL_PLAN151.json", plan)
    return plan


def verify_plan(p):
    for name, digest in p["locks"].items():
        if sha(name) != digest:
            raise RuntimeError(f"frozen source/input changed: {name}")


def run_one(cell):
    plan = json.loads((OUT / "PLAN.json").read_text())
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
    r = {
        "schema": "quartz_origin151_external_game_v1",
        "cell": c,
        "plan_sha256": sha(OUT / "PLAN.json"),
        "binary_sha256": plan["locks"][str(BIN)],
        "model_path": str(model_path(lane)),
        "model_sha256": plan["locks"][str(model_path(lane))],
        "status": "RUNNING",
        "native_wdl": None,
        "moves": [],
        "opening": plan["openings"][lane],
        "source_commit": plan["source_commit"],
    }
    native = None
    opponent = None
    ref = None
    try:
        native = Native(OUT / (c["id"] + ".native.jsonl"))
        initial = native.open(lane, [], deadline)
        initial_fen = initial.get("metadata", {}).get("fen")
        history = []
        wire_history = []
        for m in plan["openings"][lane]:
            descriptor = typed(native.state, move_id=m)
            wire_history.append(descriptor["wire"])
            native.step(m, deadline)
            history.append(m)
        if lane in ["tictactoe", "gravity_connect4", "hex5"]:
            ref = spiel_game(lane).new_initial_state()
            for a in history:
                if a not in ref.legal_actions():
                    raise RuleError("opening illegal in OpenSpiel")
                ref.apply_action(a)
            check_referee(ref, native.state)
        if engine in ["GNU Go", "MoHex"]:
            opponent = GTP(engine, lane, OUT / (c["id"] + ".gtp.jsonl"), deadline)
            for i, a in enumerate(history):
                opponent.play(a, 1 if i % 2 == 0 else -1, deadline)
        elif engine == "Stockfish":
            opponent = Fish(lane, initial_fen, OUT / (c["id"] + ".uci.jsonl"), deadline)
            opponent.moves = wire_history[:]
        elif engine == "Rapfi":
            opponent = Rapfi(lane, OUT / (c["id"] + ".rapfi.jsonl"), deadline)
        own_sign = 1 if c["own_first"] else -1
        r["candidate_player_sign"] = own_sign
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
                    min(deadline, time.monotonic() + 20),
                )
                chosen = sr["chosen"]
                m = typed(state, move_id=chosen["move_id"])
                receipt = {"native_search": sr}
            elif engine in ["GNU Go", "MoHex"]:
                action, receipt = opponent.move(side, deadline)
                if action is None:
                    r.update(
                        status="EXTERNAL_RESIGNATION",
                        native_wdl=1.0,
                        resignation_player=side,
                    )
                    break
                m = typed(state, move_id=action)
            elif engine == "Stockfish":
                wire, receipt = opponent.move(deadline)
                if wire in ["(none)", "0000"]:
                    raise RuleError("Stockfish no move while native nonterminal")
                m = typed(state, wire=wire)
            elif engine == "Rapfi":
                action, receipt = opponent.move(history, deadline)
                m = typed(state, move_id=action)
            elif engine == "Pons":
                action, receipt = pons_move(
                    history, deadline, OUT / (c["id"] + ".pons.jsonl")
                )
                m = typed(state, move_id=action)
                if sorted(
                    i for i, v in enumerate(receipt["distance_scores"]) if v != -1000
                ) != sorted(z["move_id"] for z in state["legal"]):
                    raise RuleError("Pons/native legal columns disagree")
            else:
                action, receipt = ttt_best(ref)
                m = typed(state, move_id=action)
            if own and engine in ["GNU Go", "MoHex"]:
                opponent.play(m["move_id"], side, deadline)
            if engine == "Stockfish":
                opponent.moves.append(m["wire"])
            if ref is not None:
                if m["move_id"] not in ref.legal_actions():
                    raise RuleError("move illegal in OpenSpiel")
                ref.apply_action(m["move_id"])
            next_state = native.step(m["move_id"], deadline)
            history.append(m["move_id"])
            wire_history.append(m["wire"])
            if ref is not None:
                check_referee(ref, next_state)
            r["moves"].append(
                {
                    "ply": len(history) - 1,
                    "player": side,
                    "native_turn": own,
                    "before_history_digest": state["history_digest"],
                    "action": m,
                    "receipt": receipt,
                    "after": next_state,
                }
            )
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
                r["status"] = "TERMINAL_GNU_ADJUDICATED"
                r["native_wdl"] = adj["outcome_first"] * own_sign
                r["native_raw_wdl"] = native.state["outcome_first"] * own_sign
                r["score_disagreement"] = not adj["winner_agrees_native"]
            else:
                r["status"] = (
                    "TERMINAL_NATIVE_AND_OPENSPIEL"
                    if ref is not None
                    else "TERMINAL_NATIVE"
                )
                r["native_wdl"] = native.state["outcome_first"] * own_sign
                if ref is not None:
                    r["referee"] = {
                        "engine": "OpenSpiel",
                        "terminal": ref.is_terminal(),
                        "returns": ref.returns(),
                        "full_legal_history_agreed": True,
                    }
    except (TimeoutError, subprocess.TimeoutExpired) as e:
        r.update(status="CENSORED_WALL", error=str(e))
    except RuleError as e:
        r.update(status="RULE_INCOMPATIBLE", error=str(e))
    except BaseException as e:
        r.update(
            status="EXECUTION_FAILED", error=repr(e), traceback=traceback.format_exc()
        )
    finally:
        if native is not None:
            r["native_operations"] = native.operations
            r["unreceipted_native_request"] = native.pending
            r["physical_evaluator_calls_complete"] = native.pending is None
            r["physical_evaluator_calls_scope"] = (
                "completed native operation receipts; uncompleted queries unknown"
            )
            r.setdefault("final_native_state", native.state)
            if native.state is not None:
                r.setdefault("history", native.state.get("history", []))
            try:
                native.close()
            except Exception as e:
                r["native_close_error"] = str(e)
            r["native_exitcode"] = native.p.p.returncode
        if opponent is not None:
            try:
                r["external_exitcode"] = opponent.close()
            except Exception as e:
                r["external_close_error"] = str(e)
        if native is not None:
            r["physical_evaluator_calls"] = sum(
                x["receipt"].get("search", {}).get("evaluator_calls", 0)
                for x in native.operations
            )
            r["native_operation_process_cpu_ns"] = sum(
                x["receipt"].get("operation_process_cpu_ns", 0)
                for x in native.operations
            )
            r["native_operation_wall_ns"] = sum(
                x["receipt"].get("operation_wall_ns", 0) for x in native.operations
            )
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        r["child_process_cpu_seconds"] = (after.ru_utime + after.ru_stime) - (
            child_before.ru_utime + child_before.ru_stime
        )
        r["runner_process_cpu_ns"] = time.process_time_ns() - cpu
        r["wall_seconds"] = time.monotonic() - wall
        save(path, r)
    return {
        "id": c["id"],
        "status": r["status"],
        "native_wdl": r["native_wdl"],
        "path": str(path),
        "sha256": sha(path),
    }


def summarize(p):
    receipts = []
    for c in p["cells"]:
        f = OUT / (c["id"] + ".json")
        if f.exists():
            z = json.loads(f.read_text())
            receipts.append(
                {
                    "id": c["id"],
                    "lane": c["lane"],
                    "engine": c["engine"],
                    "arm": c["arm"],
                    "status": z["status"],
                    "native_wdl": z["native_wdl"],
                    "path": str(f),
                    "sha256": sha(f),
                    "score_disagreement": z.get("score_disagreement", False),
                }
            )
    s = {
        "schema": "quartz_origin151_external_summary_v1",
        "planned": len(p["cells"]),
        "executed": len(receipts),
        "complete": len(receipts) == len(p["cells"]),
        "plan_path": str(OUT / "PLAN.json"),
        "plan_sha256": sha(OUT / "PLAN.json"),
        "statuses": dict(collections.Counter(x["status"] for x in receipts)),
        "wdl": dict(
            collections.Counter(
                str(x["native_wdl"]) for x in receipts if x["native_wdl"] is not None
            )
        ),
        "receipts": receipts,
        "blocked": p["blocked"],
    }
    save(OUT / "SUMMARY.json", s)
    save(D / "EXTERNAL_EXECUTION151.json", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.plan:
        print(json.dumps({"planned": prepare_plan()["planned_games"]}))
        return
    p = json.loads((OUT / "PLAN.json").read_text())
    if a.run:
        verify_plan(p)
        jobs = [c for c in p["cells"] if not (OUT / (c["id"] + ".json")).exists()]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, min(2, a.workers))
        ) as ex:
            for r in ex.map(run_one, jobs):
                print(json.dumps(r), flush=True)
        verify_plan(p)
    if a.run or a.summarize:
        s = summarize(p)
        print(json.dumps({k: v for k, v in s.items() if k != "receipts"}), flush=True)


if __name__ == "__main__":
    main()
