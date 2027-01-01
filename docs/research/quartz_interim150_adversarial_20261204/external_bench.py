#!/usr/bin/env python3
"""Interim150 external games: benchmark transport only, frozen engine/model code.

Uses existing Rust chess referee and existing Python Go/Gomoku adapters.
No search algorithm, game rule, model weights or training code is changed.
"""

from pathlib import Path
import argparse, collections, hashlib, json, os, re, select, subprocess, sys, time, traceback

for _thread_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_key] = "1"
import numpy as np

D = Path(__file__).resolve().parent
ROOT = D.parents[2]
OLD_RUN = ROOT.parent / "quartz_origin150_direct_decision_run_20261204"
RUN = ROOT.parent / "quartz_interim150_adversarial_run_20261204" / "external"
BIN = OLD_RUN / "mcts_demo150"
OLD_DOC = ROOT / "docs/research/quartz_origin150_direct_decision_20261204"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OLD_DOC))
from quartz import qipc
from quartz.game_adapters import GoGameAdapter, GomokuGameAdapter
from rapfi150_teacher import parse_move_and_model

ENV = dict(
    os.environ,
    QUARTZ_DISABLE_QIPC_SHM="1",
    QUARTZ_DISABLE_NN_CACHE="1",
    QUARTZ_NO_COMPILE="1",
    QUARTZ_DISABLE_ASYNC_PIPELINE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
for _k in list(ENV):
    if _k.startswith(("QUARTZ_ORIGIN", "QUARTZ_MEMORY", "QUARTZ14", "QUARTZ150_")):
        ENV.pop(_k)
ENG = json.loads((OLD_DOC / "ENGINES150.json").read_text())["external"]
RAPFI_DIR = (
    ROOT.parent / "quartz_external_engines_20261120/rapfi_release_250615/unpacked"
)
RAPFI_EXE = RAPFI_DIR / "pbrain-rapfi-linux-clang-avx2"
COMMON = dict(
    iters=16,
    n_threads=1,
    batch_size=1,
    batch_timeout_us=1,
    halt_mode="fixed",
    c_puct=2.0,
    prior_refresh_rate=0.0,
    root_only_shaping=False,
    vl_mode="off",
)
ARMS = {
    "baseline": dict(COMMON, search_profile="baseline", meta_cert=0),
    "candidate_transfer": dict(COMMON, search_profile="quartz", meta_cert=23),
}
LANES = [
    "chess",
    "chess960",
    "go9_cn",
    "go9_jp",
    "go13_cn",
    "go13_jp",
    "go19_cn",
    "go19_jp",
    "gomoku15_free",
    "gomoku15_std",
]
BLOCKED = {
    "hex5_MoHex": "No existing arbitrary-history native Hex5 query/server; frozen hetero CLI cannot play an external opponent.",
    "gravity_connect4_Pons": "No existing arbitrary-history native C4 query/server; do not invent a new MCTS.",
    "go5_cn_GNUgo": "Main native server does not dispatch Go5.",
    "go9_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "go13_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "go19_kr_GNUgo": "GNU Go has no matching Korean rules contract; Japanese substitution excluded.",
    "gomoku15_renju_Rapfi": "Existing Python referee treats every empty cell as legal; no generic native apply/legal endpoint; native/external forbidden-move parity unresolved.",
    "gomoku15_omok_Rapfi": "No frozen external Rapfi matching Omok rules configuration.",
    "gomoku15_caro_Rapfi": "No frozen external Rapfi matching Caro rules configuration.",
}


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def event(p, obj):
    with Path(p).open("a") as f:
        f.write(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


def cells():
    out = []
    for lane in LANES:
        for opening in range(2):
            for own_black in (True, False):
                for arm in ARMS:
                    out.append(
                        dict(
                            id=f"{lane}_o{opening}_{'black' if own_black else 'white'}_{arm}",
                            lane=lane,
                            opening=opening,
                            own_black=own_black,
                            arm=arm,
                            cap=120
                            if lane.startswith(("go", "chess"))
                            and not lane.startswith("gomoku")
                            else 225,
                            seed=1609000 + LANES.index(lane) * 100 + opening,
                        )
                    )
    return out


def plan():
    locks = {
        str(BIN): sha(BIN),
        str(Path(__file__)): sha(__file__),
        str(ROOT / "quartz/qipc.py"): sha(ROOT / "quartz/qipc.py"),
        str(ROOT / "quartz/game_adapters.py"): sha(ROOT / "quartz/game_adapters.py"),
        str(OLD_DOC / "rapfi150_teacher.py"): sha(OLD_DOC / "rapfi150_teacher.py"),
        str(ROOT / "src/mcts/hetero139_nn.rs"): sha(ROOT / "src/mcts/hetero139_nn.rs"),
    }
    for k in ("stockfish", "gnugo"):
        z = ENG[k]
        assert sha(z["path"]) == z["sha256"]
        locks[z["path"]] = z["sha256"]
    for p in [
        RAPFI_EXE,
        RAPFI_DIR / "config.toml",
        RAPFI_DIR / "model210901.bin",
        *sorted(RAPFI_DIR.glob("mix9svq*.bin.lz4")),
    ]:
        locks[str(p)] = sha(p)
    for lane in LANES:
        p = OLD_RUN / "models" / lane / "1507" / "B.bin"
        locks[str(p)] = sha(p)
        if lane != "chess960":
            p = OLD_RUN / f"train_{lane}.jsonl"
            locks[str(p)] = sha(p)
    return dict(
        schema="quartz_interim150_external_v1",
        source_commit="7730cae3b7e15756ede88cab3986d4306997f013",
        arms=ARMS,
        cells=cells(),
        blocked=BLOCKED,
        locks=locks,
        transport_validation=dict(
            lanes=[x for x in LANES if x != "chess960"],
            samples="first frozen Origin150 training row per lane",
            requirement="native QIPC planes signed64 hash vs stored native x; max_abs <= 1e-6",
            unscored=True,
            iterations=1,
        ),
        rapfi_board_colors="SELF=1, OPPO=2 relative to requested side; source getPosition in command/gomocup.cpp",
        budgets=dict(
            native_iterations=16,
            stockfish_nodes=512,
            gnugo_level=1,
            rapfi_ms=100,
            wall_seconds_per_game=60,
        ),
        openings=dict(
            chess=[["e2e4", "e7e5", "g1f3", "b8c6"], ["d2d4", "d7d5", "c2c4", "e7e6"]],
            chess960_indices=[137, 731],
            go="opening0 center/left-neighbor; opening1 (2,2)/(n-3,n-3), exactly two legal initial plies",
            gomoku15=[[112, 111], [96, 128]],
        ),
        scope="80 actual matched external-opponent games; frozen B1507 same weights per native arm; generic quartz/meta23 partial transfer, not historical A1/C3LI outside Gomoku7. No new algorithm/model/rule development.",
        limitations=[
            "Chess dense callback aliases differ from native SmallNet at duplicated legal policy ids; same-weight transport variant.",
            "Go referee is existing Python project adapter; native per-move search reconstructs serialized board/ko/capture/pass, not full superko history. Illegal recommendations are incompatibility, never silently replaced.",
            "Go official final_score is diagnostic; project-adapter and external score differences remain explicit.",
            "No cost equality between external engines and native MCTS; controlled comparison is baseline vs candidate against same fixed opponent, colors and opening.",
            "Timeouts/ply limits are censored, rule incompatibility and runtime failures remain separate.",
            "Shared host and up to three benchmark workers: elapsed time is diagnostic, not a speedup measurement.",
        ],
    )


class SmallCallback:
    def __init__(self, path):
        raw = Path(path).read_bytes()
        assert raw[:8] == b"QZ139MLP"
        dim, h, n = np.frombuffer(raw[8:20], dtype="<u4").tolist()
        assert (dim, h) == (256, 32)
        self.n = n
        v = np.frombuffer(raw[20:], dtype="<f4").copy()
        i = 0

        def take(shape):
            nonlocal i
            k = int(np.prod(shape))
            z = v[i : i + k].reshape(shape)
            i += k
            return z

        self.w1 = take((32, 256))
        self.b1 = take((32,))
        self.wp = take((n, 32))
        self.bp = take((n,))
        self.wv = take((32,))
        self.bv = take((1,))[0]
        assert i == v.size
        self.hashes = {}
        self.rows = 0
        self.first_feature = None
        self.first_planes_sha = None

    def mapping(self, n):
        if n not in self.hashes:
            ids = []
            signs = []
            for i in range(n):
                k = (i + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
                k = ((k ^ (k >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
                k = ((k ^ (k >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
                k ^= k >> 31
                ids.append(k % 256)
                signs.append(1 if k >> 63 == 0 else -1)
            self.hashes[n] = (np.asarray(ids), np.asarray(signs, dtype=np.float32))
        return self.hashes[n]

    def feature(self, x):
        x = np.asarray(x, dtype=np.float32)
        assert np.isfinite(x).all()
        ids, signs = self.mapping(len(x))
        y = np.zeros(256, dtype=np.float32)
        np.add.at(y, ids, x * signs)
        norm = np.sqrt(
            np.maximum(np.float32(1), np.float32(np.count_nonzero(x)) / np.float32(256))
        )
        y /= norm
        return y

    def __call__(self, req):
        na, x, *_ = req
        assert na == self.n
        x = np.asarray(x, dtype=np.float32)
        y = self.feature(x)
        if self.first_feature is None:
            self.first_feature = y.copy()
            self.first_planes_sha = hashlib.sha256(
                x.astype("<f4").tobytes()
            ).hexdigest()
        h = np.maximum(self.w1 @ y + self.b1, 0)
        z = self.wp @ h + self.bp
        p = np.exp(z - z.max()).astype(np.float32)
        val = float(np.tanh(self.wv @ h + self.bv))
        self.rows += 1
        return p, val


class Native:
    def __init__(self, lane, log):
        self.log = Path(log).open("wb")
        self.proc = subprocess.Popen(
            [str(BIN), "--server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=ENV,
            bufsize=0,
            cwd=ROOT,
        )
        self.net = SmallCallback(OLD_RUN / "models" / lane / "1507" / "B.bin")
        self.lane = lane
        self.progress = {}
        self.audit = Path(str(log) + ".wire.jsonl")

    def request(self, obj, deadline):
        event(
            self.audit,
            dict(kind="request", data=obj, physical_rows_before=self.net.rows),
        )
        qipc.proc_write_json_line(self.proc, obj)
        before = self.net.rows
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("game wall cap")
            kind, data = qipc.proc_read_message(self.proc, timeout_s=remaining)
            if kind == "json":
                if data is None:
                    continue
                event(
                    self.audit,
                    dict(
                        kind="response", data=data, physical_rows=self.net.rows - before
                    ),
                )
                if "error" in data:
                    raise RuntimeError(data)
                return data, self.net.rows - before
            if kind != "frame":
                raise RuntimeError(("NATIVE_EOF", self.proc.poll()))
            fk, payload = data
            event(
                self.audit,
                dict(
                    kind="qipc_request",
                    frame=fk,
                    bytes=len(payload),
                    payload_sha256=hashlib.sha256(payload).hexdigest(),
                    physical_rows_before=self.net.rows,
                ),
            )
            if fk == qipc.QIPC_EVAL_REQ:
                p, v = self.net(qipc.unpack_qipc_eval_req(payload))
                qipc.proc_write_qipc_frame(
                    self.proc, qipc.QIPC_EVAL_RESP, qipc.pack_qipc_eval_resp(p, v)
                )
            elif fk == qipc.QIPC_BATCH_EVAL_REQ:
                rs = qipc.unpack_qipc_batch_eval_req(payload)
                pv = [self.net(r) for r in rs]
                qipc.proc_write_qipc_frame(
                    self.proc,
                    qipc.QIPC_BATCH_EVAL_RESP,
                    qipc.pack_qipc_batch_eval_resp(
                        [z[0] for z in pv], [z[1] for z in pv]
                    ),
                )
            else:
                raise RuntimeError(("UNSUPPORTED_NATIVE_FRAME", fk))

    def close(self):
        try:
            qipc.proc_write_json_line(self.proc, dict(cmd="quit"))
            self.proc.wait(timeout=1)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        self.log.close()


class Lines:
    def __init__(self, argv, log, cwd=None):
        self.err = Path(str(log) + ".stderr").open("wb")
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            bufsize=0,
            cwd=cwd,
            env=ENV,
        )
        self.buf = b""
        self.log = []
        self.wire = Path(str(log) + ".wire.jsonl")

    def send(self, s):
        self.log.append("> " + s)
        event(self.wire, dict(direction="send", line=s))
        self.proc.stdin.write((s + "\n").encode())
        self.proc.stdin.flush()

    def line(self, deadline):
        while b"\n" not in self.buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("external game wall cap")
            rd, _, _ = select.select([self.proc.stdout], [], [], remaining)
            if not rd:
                raise TimeoutError("external read deadline")
            b = os.read(self.proc.stdout.fileno(), 65536)
            if not b:
                raise RuntimeError(("EXTERNAL_EOF", self.proc.poll()))
            self.buf += b
        a, self.buf = self.buf.split(b"\n", 1)
        s = a.decode(errors="replace").strip()
        self.log.append(s)
        event(self.wire, dict(direction="receive", line=s))
        return s

    def until(self, fn, deadline):
        out = []
        while True:
            s = self.line(deadline)
            out.append(s)
            if fn(s):
                return out

    def close(self, cmd="quit"):
        try:
            self.send(cmd)
            self.proc.wait(timeout=1)
        except Exception:
            self.proc.kill()
            self.proc.wait()
        self.err.close()


class GTP:
    def __init__(self, lane, log, deadline):
        n = int(lane[2:].split("_")[0])
        rule = "--chinese-rules" if lane.endswith("_cn") else "--japanese-rules"
        self.p = Lines(
            [
                ENG["gnugo"]["path"],
                "--mode",
                "gtp",
                rule,
                "--level",
                "1",
                "--seed",
                "16090",
            ],
            log,
            RUN,
        )
        self.id = 0
        self.n = n
        try:
            for s in ["name", f"boardsize {n}", "clear_board", "komi 7.5"]:
                self.cmd(s, deadline)
        except BaseException:
            self.p.close()
            raise

    def cmd(self, s, deadline):
        self.id += 1
        self.p.send(f"{self.id} {s}")
        lines = []
        while True:
            x = self.p.line(deadline)
            if x == "":
                break
            lines.append(x)
        raw = "\n".join(lines)
        if not raw.startswith("=" + str(self.id)):
            raise ValueError(("GTP_ERROR", s, raw))
        return raw[len(str(self.id)) + 1 :].strip()

    def coord(self, a):
        return (
            "pass"
            if a == self.n * self.n
            else "ABCDEFGHJKLMNOPQRSTUVWXYZ"[a % self.n] + str(a // self.n + 1)
        )

    def parse(self, s):
        if s.lower() == "resign":
            return None
        if s.lower() == "pass":
            return self.n * self.n
        m = re.fullmatch(r"([A-Za-z])(\d+)", s)
        assert m, s
        return (int(m[2]) - 1) * self.n + "ABCDEFGHJKLMNOPQRSTUVWXYZ".index(
            m[1].upper()
        )

    def close(self):
        self.p.close()


def rapfi_move(history, rule, deadline, log):
    # BOARD flags describe self/opponent, not absolute black/white. Replay order
    # is retained; the actual engine/referee implements every game rule.
    assert len(history) < 225 and len(history) == len(set(history))
    side = len(history) % 2
    wire = [
        "START 15",
        f"INFO rule {rule}",
        "INFO timeout_turn 100",
        "INFO thread_num 1",
        "BOARD",
    ]
    wire += [
        f"{a % 15},{a // 15},{1 if i % 2 == side else 2}" for i, a in enumerate(history)
    ]
    wire += ["DONE"]
    eng = Lines([str(RAPFI_EXE)], log, RAPFI_DIR)
    start = time.monotonic_ns()
    try:
        for x in wire:
            eng.send(x)
        ans = eng.until(
            lambda x: bool(re.fullmatch(r"[0-9]{1,2},[0-9]{1,2}", x)), deadline
        )
        rr = parse_move_and_model("\n".join(ans), rule)
        assert rr["compatible_weight_reported"], rr
        assert rr["flat_action"] not in history, rr
        return dict(
            status="OK",
            requested_wall_ms=100,
            requested_threads=1,
            elapsed_wall_ns=time.monotonic_ns() - start,
            wire=str(eng.wire),
            **rr,
        )
    finally:
        eng.close("END")


def chess_game(c, native, deadline, log):
    lane = c["lane"]
    is960 = lane == "chess960"
    req = dict(cmd="chess_state", game=lane)
    if is960:
        req["chess960_index"] = [137, 731][c["opening"]]
    s, _ = native.request(req, deadline)
    init_fen = s["fen"]
    h = []
    if not is960:
        for m in [["e2e4", "e7e5", "g1f3", "b8c6"], ["d2d4", "d7d5", "c2c4", "e7e6"]][
            c["opening"]
        ]:
            assert m in s["legal_moves"]
            s, _ = native.request(
                dict(
                    cmd="chess_apply",
                    game=lane,
                    fen=s["fen"],
                    chess_history_hashes=s["history_hashes"],
                    move_uci=m,
                ),
                deadline,
            )
            h.append(m)
    fish = Lines([ENG["stockfish"]["path"]], log, RUN)
    moves = []
    attempts = []
    out = dict(
        initial_fen=init_fen,
        opening_uci=h.copy(),
        referee="native chess_state/chess_apply",
        evaluator_variant="frozen B1507 dense-QIPC same-weight transport; possible typed-action alias difference",
    )
    native.progress = out
    try:
        fish.send("uci")
        fish.until(lambda x: x == "uciok", deadline)
        for x in [
            "setoption name Threads value 1",
            "setoption name Hash value 16",
            "setoption name UCI_Chess960 value " + ("true" if is960 else "false"),
            "isready",
        ]:
            fish.send(x)
        fish.until(lambda x: x == "readyok", deadline)
        while not s["terminal"] and len(h) < c["cap"]:
            own = (s["side_to_move"] == "w") == c["own_black"]
            before = time.monotonic_ns()
            out["pending_attempt"] = dict(ply=len(h), own=own)
            event(
                Path(str(log) + ".events.jsonl"),
                dict(kind="start_attempt", **out["pending_attempt"]),
            )
            if own:
                r, rows = native.request(
                    dict(
                        cmd="search_nn",
                        game=lane,
                        fen=s["fen"],
                        chess_history_hashes=s["history_hashes"],
                        seed=c["seed"],
                        **ARMS[c["arm"]],
                    ),
                    deadline,
                )
                m = r["best_move_uci"]
                receipt = dict(native=r, physical_rows=rows)
            else:
                # Full UCI move history preserves repetition for ordinary chess.
                fish.send(
                    "position fen " + init_fen + (" moves " + " ".join(h) if h else "")
                )
                fish.send("go nodes 512")
                ans = fish.until(lambda x: x.startswith("bestmove "), deadline)
                m = ans[-1].split()[1]
                actual_nodes = [
                    int(z)
                    for line in ans
                    for z in re.findall(r"(?:^| )nodes ([0-9]+)(?: |$)", line)
                ]
                receipt = dict(
                    external=ans,
                    requested_nodes=512,
                    reported_nodes=actual_nodes[-1] if actual_nodes else None,
                )
            attempt = dict(
                ply=len(h),
                own=own,
                move=m,
                legal=m in s["legal_moves"],
                wall_ns=time.monotonic_ns() - before,
                **receipt,
            )
            attempts.append(attempt)
            out.pop("pending_attempt", None)
            event(
                Path(str(log) + ".events.jsonl"),
                dict(kind="completed_attempt", **attempt),
            )
            if m not in s["legal_moves"]:
                out.update(
                    status="RULE_INCOMPATIBLE",
                    reason="native/UCI legal or Chess960 castling notation mismatch",
                    incompatible_move=m,
                    legal=s["legal_moves"],
                )
                break
            moves.append(attempt)
            h.append(m)
            s, _ = native.request(
                dict(
                    cmd="chess_apply",
                    game=lane,
                    fen=s["fen"],
                    chess_history_hashes=s["history_hashes"],
                    move_uci=m,
                ),
                deadline,
            )
        else:
            out["status"] = "TERMINAL" if s["terminal"] else "CENSORED_PLY"
            if s["terminal"]:
                out["native_wdl"] = s["outcome_white"] * (1 if c["own_black"] else -1)
        out.update(moves=moves, history=h, final_native_state=s)
        return out
    finally:
        out.update(moves=moves, attempts=attempts, history=h, final_native_state=s)
        write(Path(str(log) + ".wire.json"), fish.log)
        fish.close()


def board_game(c, native, deadline, log):
    lane = c["lane"]
    isgo = lane.startswith("go") and not lane.startswith("gomoku")
    if isgo:
        n = int(lane[2:].split("_")[0])
        chinese = lane.endswith("_cn")
        s = GoGameAdapter(
            n,
            7.5,
            scoring="area" if chinese else "territory",
            ruleset="chinese" if chinese else "japanese",
        )
        h = (
            [(n // 2) * n + n // 2, (n // 2) * n + n // 2 - 1]
            if c["opening"] == 0
            else [2 * n + 2, (n - 3) * n + n - 3]
        )
    else:
        n = 15
        s = GomokuGameAdapter(15, 5, variant=lane)
        h = [[112, 111], [96, 128]][c["opening"]].copy()
    for a in h:
        assert a in s.legal_moves() and not s.is_terminal()
        s.apply_move(a)
    out = dict(
        opening=h.copy(),
        referee="existing quartz.game_adapters." + type(s).__name__,
        evaluator_variant="frozen B1507 native-planes signed hash via dense QIPC; unique placement/pass action ids",
    )
    native.progress = out
    gnu = None
    moves = []
    attempts = []
    try:
        gnu = GTP(lane, log, deadline) if isgo else None
        if gnu:
            for i, a in enumerate(h):
                gnu.cmd(
                    f"play {'black' if i % 2 == 0 else 'white'} {gnu.coord(a)}",
                    deadline,
                )
        while not s.is_terminal() and len(h) < c["cap"]:
            if time.monotonic() >= deadline:
                raise TimeoutError("game wall cap")
            own = (s.current_player() == 0) == c["own_black"]
            before = time.monotonic_ns()
            out["pending_attempt"] = dict(ply=len(h), own=own)
            event(
                Path(str(log) + ".events.jsonl"),
                dict(kind="start_attempt", **out["pending_attempt"]),
            )
            if own:
                req = dict(
                    cmd="search_nn",
                    game=lane,
                    board=list(s._board),
                    player=s._player,
                    seed=c["seed"],
                    **ARMS[c["arm"]],
                )
                if isgo:
                    req.update(
                        go_ruleset=s._ruleset,
                        go_scoring=s._scoring,
                        go_komi=s._komi,
                        go_allow_suicide=False,
                        passes=s._passes,
                        ko_point=s._ko_point if s._ko_point is not None else -1,
                        black_caps=s._black_caps,
                        white_caps=s._white_caps,
                    )
                r, rows = native.request(req, deadline)
                a = int(r["best_move"])
                receipt = dict(native=r, physical_rows=rows)
            elif gnu:
                color = "black" if s.current_player() == 0 else "white"
                raw = gnu.cmd("genmove " + color, deadline)
                a = gnu.parse(raw)
                receipt = dict(external=raw, requested_level=1)
            else:
                rule = 0 if lane == "gomoku15_free" else 1
                rr = rapfi_move(
                    h, rule, deadline, Path(str(log) + f".rapfi_ply{len(h)}")
                )
                receipt = dict(external=rr)
                a = rr["flat_action"]
            legal = s.legal_moves()
            attempt = dict(
                ply=len(h),
                own=own,
                move=a,
                legal=a in legal,
                resign=a is None,
                wall_ns=time.monotonic_ns() - before,
                **receipt,
            )
            attempts.append(attempt)
            out.pop("pending_attempt", None)
            event(
                Path(str(log) + ".events.jsonl"),
                dict(kind="completed_attempt", **attempt),
            )
            if a is None:
                out.update(
                    status="TERMINAL_RESIGN", native_wdl=1, reason="external resigned"
                )
                break
            if a not in legal:
                out.update(
                    status="RULE_INCOMPATIBLE",
                    reason="engine move outside existing project referee legal actions",
                    incompatible_move=a,
                    legal=legal,
                )
                break
            color = "black" if s.current_player() == 0 else "white"
            if gnu and own:
                gnu.cmd(f"play {color} {gnu.coord(a)}", deadline)
            moves.append(attempt)
            s.apply_move(a)
            h.append(a)
        else:
            if s.is_terminal():
                w = s.outcome_for_black()
                out["status"] = "TERMINAL_VOID" if w is None else "TERMINAL"
                if w is not None:
                    out["native_wdl"] = float(w) * (1 if c["own_black"] else -1)
                if gnu and time.monotonic() < deadline:
                    try:
                        out["gnu_final_score"] = gnu.cmd("final_score", deadline)
                    except Exception as e:
                        out["gnu_final_score_error"] = repr(e)
            else:
                out["status"] = "CENSORED_PLY"
        out.update(
            moves=moves,
            history=h,
            final_board=s._board,
            player=s._player,
            final_terminal=s.is_terminal(),
            rule_state=dict(
                passes=getattr(s, "_passes", None),
                ko_point=getattr(s, "_ko_point", None),
                black_caps=getattr(s, "_black_caps", None),
                white_caps=getattr(s, "_white_caps", None),
            ),
        )
        return out
    finally:
        out.update(
            moves=moves,
            attempts=attempts,
            history=h,
            final_board=s._board,
            player=s._player,
            final_terminal=s.is_terminal(),
            rule_state=dict(
                passes=getattr(s, "_passes", None),
                ko_point=getattr(s, "_ko_point", None),
                black_caps=getattr(s, "_black_caps", None),
                white_caps=getattr(s, "_white_caps", None),
            ),
        )
        if gnu:
            write(Path(str(log) + ".wire.json"), gnu.p.log)
            gnu.close()


def run_one(c):
    p = RUN / (c["id"] + ".json")
    if p.exists():
        return json.loads(p.read_text())
    native = None
    started = time.monotonic()
    deadline = started + 60
    try:
        native = Native(c["lane"], RUN / (c["id"] + ".native.stderr"))
        ans = (
            chess_game(c, native, deadline, RUN / c["id"])
            if c["lane"].startswith("chess")
            else board_game(c, native, deadline, RUN / c["id"])
        )
    except TimeoutError as e:
        ans = dict(
            native.progress if native else {},
            status="CENSORED_TIMEOUT",
            error=repr(e),
            traceback=traceback.format_exc(),
        )
    except Exception as e:
        ans = dict(
            native.progress if native else {},
            status="EXECUTION_FAILED",
            error=repr(e),
            traceback=traceback.format_exc(),
        )
    finally:
        rows = native.net.rows if native else 0
        if native:
            native.close()
    ans.update(
        cell=c, wall_seconds=time.monotonic() - started, physical_rows_total=rows
    )
    write(p, ans)
    print(
        "EXTERNAL_GAME",
        c["id"],
        ans["status"],
        ans.get("native_wdl"),
        round(ans["wall_seconds"], 2),
        flush=True,
    )
    return ans


def validate_transport(P):
    path = RUN / "TRANSPORT_VALIDATION.json"
    if path.exists():
        out = json.loads(path.read_text())
        assert out["plan_sha"] == sha(RUN / "PLAN.json")
        assert out["all_pass"], out
        return out
    out = dict(plan_sha=sha(RUN / "PLAN.json"), all_pass=True, unscored=True, rows=[])
    for lane in P["transport_validation"]["lanes"]:
        sample = json.loads((OLD_RUN / f"train_{lane}.jsonl").open().readline())
        native = None
        try:
            native = Native(lane, RUN / f"validation_{lane}.native.stderr")
            deadline = time.monotonic() + 30
            if lane == "chess":
                state, _ = native.request(dict(cmd="chess_state", game=lane), deadline)
                for move in sample["history_debug"]:
                    state, _ = native.request(
                        dict(
                            cmd="chess_apply",
                            game=lane,
                            fen=state["fen"],
                            chess_history_hashes=state["history_hashes"],
                            move_uci=move,
                        ),
                        deadline,
                    )
                req = dict(
                    cmd="search_nn",
                    game=lane,
                    fen=state["fen"],
                    chess_history_hashes=state["history_hashes"],
                )
            else:
                go = lane.startswith("go") and not lane.startswith("gomoku")
                if go:
                    n = int(lane[2:].split("_")[0])
                    cn = lane.endswith("_cn")
                    state = GoGameAdapter(
                        n,
                        7.5,
                        scoring="area" if cn else "territory",
                        ruleset="chinese" if cn else "japanese",
                    )
                else:
                    state = GomokuGameAdapter(15, 5, variant=lane)
                for move in sample["history"]:
                    state.apply_move(move)
                req = dict(
                    cmd="search_nn",
                    game=lane,
                    board=list(state._board),
                    player=state._player,
                )
                if go:
                    req.update(
                        go_ruleset=state._ruleset,
                        go_scoring=state._scoring,
                        go_komi=state._komi,
                        go_allow_suicide=False,
                        passes=state._passes,
                        ko_point=state._ko_point if state._ko_point is not None else -1,
                        black_caps=state._black_caps,
                        white_caps=state._white_caps,
                    )
            req.update(ARMS["baseline"])
            req["iters"] = 1
            native.request(req, deadline)
            expected = np.asarray(sample["x"], dtype=np.float32)
            actual = native.net.first_feature
            assert actual is not None
            error = float(np.max(np.abs(actual - expected)))
            row = dict(
                lane=lane,
                status="PASS" if error <= 1e-6 else "FAIL",
                max_abs=error,
                byte_identical=actual.tobytes() == expected.tobytes(),
                physical_rows=native.net.rows,
                first_native_planes_sha=native.net.first_planes_sha,
                native_stored_feature_sha=hashlib.sha256(
                    expected.astype("<f4").tobytes()
                ).hexdigest(),
            )
        except Exception as e:
            row = dict(
                lane=lane,
                status="FAILED_EXECUTION",
                error=repr(e),
                traceback=traceback.format_exc(),
            )
        finally:
            if native:
                native.close()
        out["rows"].append(row)
        out["all_pass"] &= row["status"] == "PASS"
    write(path, out)
    assert out["all_pass"], out
    return out


def summarize(P, plan_sha):
    out = [
        json.loads((RUN / (c["id"] + ".json")).read_text())
        for c in P["cells"]
        if (RUN / (c["id"] + ".json")).exists()
    ]
    target = RUN / "SUMMARY.json"
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    write(
        tmp,
        dict(
            plan_sha=plan_sha,
            planned=len(P["cells"]),
            completed=len(out),
            results=out,
            statuses=dict(collections.Counter(x["status"] for x in out)),
            blocked=P["blocked"],
            scope=P["scope"],
        ),
    )
    tmp.replace(target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--plan-sha")
    ap.add_argument("--cell")
    a = ap.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if a.plan:
        p = RUN / "PLAN.json"
        if p.exists():
            assert json.loads(p.read_text()) == plan()
        else:
            write(p, plan())
        print(
            json.dumps(
                dict(plan=str(p), sha=sha(p), cells=len(cells()), blocked=BLOCKED),
                indent=2,
            )
        )
        return
    if not (a.run or a.validate or a.summarize) or not a.plan_sha:
        raise SystemExit(
            "Use --plan, then --validate/--run --plan-sha HASH after parent freeze."
        )
    p = RUN / "PLAN.json"
    assert p.exists() and sha(p) == a.plan_sha
    P = json.loads(p.read_text())
    for f, h in P["locks"].items():
        assert sha(f) == h, ("INPUT_CHANGED", f)
    if a.summarize:
        summarize(P, a.plan_sha)
        return
    validation = validate_transport(P)
    print("TRANSPORT_VALIDATION", validation["all_pass"], flush=True)
    if a.validate:
        return
    cs = [x for x in P["cells"] if a.cell is None or x["id"] == a.cell]
    assert cs and 1 <= a.workers <= 3
    if a.workers == 1:
        for c in cs:
            run_one(c)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            list(pool.map(run_one, cs, chunksize=1))
    summarize(P, a.plan_sha)


if __name__ == "__main__":
    main()
