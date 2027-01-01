#!/usr/bin/env python3
"""Origin165 C06/C09 Segregated Heterogeneous External-Engine & Exact-Oracle Evaluation Suite.

STRICT SEGREGATION CONTRACT (R06, NEXT165 §3):
  Every metric produced by this script is tagged `diagnostic_only=True` and is NEVER mixed
  into native equal-CPU G1-G7 deployment gate verdicts, MathHarness165 empirical scores, or P2.

Covers ALL 8 external runtimes across ALL 6 game families in EXT_RUNTIME:
  1. Stockfish 16 (UCI)          -> chess, chess960
  2. Pons c4solver (exact)       -> gravity_connect4
  3. GNU Go 3.8 (GTP)            -> go9_jp, go9_cn, go13_jp, go13_cn (komi 7.5)
  4. MoHex 2.0 (GTP)             -> hex5 (reuse_subtree 0 + clean respawn)
  5. Rapfi search (Gomocup)      -> gomoku9, gomoku15_std, gomoku15_renju, gomoku15_free, gomoku15_omok
  6. Rapfi NNUE (--quartz-eval)  -> rapfi15, gomoku15_free
  7. NN7_X1.pt (7x7 ResNet)      -> gomoku7 (canonical engine_nohistory_all8)
  8. OpenSpiel pyspiel (minimax) -> tictactoe

Subcommands:
  --mode probe (C06): Held-out test-root alignment of V2_frozen, V5eb_rep164 (CN Go),
                      V5eb_rep165, and AbInitio_w{8,16}_G3 (ABINITIO8_165).
  --mode games (C09): Matched-opening terminal matches of V2_frozen, V5eb_rep164 (CN Go),
                      V5eb_rep165, and AbInitio_w16_G3 against all 8 external runtimes.
"""

import argparse
import gzip
import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import engine165 as E

RT = E.EXT_RUNTIME
GPY = "/home/cosmosapjw/quantum/research/quartz_origin159_gpu_env_20261207/bin/python"
OPENSPIEL_SITE = next((RT / "open_spiel/venv/lib").glob("python*/site-packages"))
ENV_CLEAN = {
    **os.environ,
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
CN_MID_CUT = {"go9_cn": 55, "go13_cn": 110, "go9_jp": 55, "go13_jp": 110}


class LineProc:
    def __init__(self, argv, cwd=None):
        self.p = subprocess.Popen(
            list(map(str, argv)),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=str(cwd) if cwd else None,
            env=ENV_CLEAN,
            bufsize=0,
        )
        self.buf = b""

    def send(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def line(self, timeout=20.0):
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("external engine reply timeout")
            ready, _, _ = select.select([self.p.stdout], [], [], min(rem, 1.0))
            if ready:
                b = os.read(self.p.stdout.fileno(), 65536)
                if not b:
                    raise RuntimeError(f"external EOF rc={self.p.poll()}")
                self.buf += b
            elif self.p.poll() is not None:
                raise RuntimeError(f"external exited {self.p.returncode}")
        x, self.buf = self.buf.split(b"\n", 1)
        return x.rstrip(b"\r").decode(errors="replace")

    def until(self, pred, timeout=20.0):
        out = []
        while True:
            s = self.line(timeout)
            out.append(s)
            if pred(s):
                return out

    def close(self, quit_cmd="quit"):
        if self.p.poll() is None:
            try:
                if quit_cmd:
                    self.send(quit_cmd)
                self.p.stdin.close()
                self.p.wait(timeout=2)
            except Exception:
                self.p.kill()
                self.p.wait()


def go_coord(a, n, skip_i=True):
    if a == n * n:
        return "pass"
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ" if skip_i else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[a % n] + str(a // n + 1)


def parse_go_coord(text, n, skip_i=True):
    s = text.strip().lower()
    if s == "resign":
        return None
    if s == "pass":
        return n * n
    m = re.fullmatch(r"([a-z])(\d+)", s)
    if not m:
        return None
    letters = "abcdefghjklmnopqrstuvwxyz" if skip_i else "abcdefghijklmnopqrstuvwxyz"
    x = letters.index(m.group(1))
    y = int(m.group(2)) - 1
    if 0 <= x < n and 0 <= y < n:
        return y * n + x
    return None


class GtpEngine:
    def __init__(self, engine, n, rule="--chinese-rules"):
        self.engine = engine
        self.n = n
        self.rule = rule
        self._spawn()

    def _spawn(self):
        self.i = 0
        if self.engine == "mohex":
            self.p = LineProc([RT / "mohex/mohex"], cwd=RT / "mohex")
        else:
            self.p = LineProc(
                [
                    RT / "gnugo/gnugo",
                    "--mode",
                    "gtp",
                    self.rule,
                    "--level",
                    "1",
                    "--seed",
                    "1657901",
                ]
            )
        for cmd in (f"boardsize {self.n}", "clear_board"):
            self.cmd(cmd)
        if self.engine == "mohex":
            for cmd in (
                "param_mohex max_games 256",
                "param_mohex max_time 1",
                "param_mohex num_threads 1",
                "param_mohex reuse_subtree 0",
            ):
                self.cmd(cmd)
        else:
            self.cmd("komi 7.5")

    def cmd(self, s):
        self.i += 1
        self.p.send(f"{self.i} {s}")
        lines = []
        while True:
            x = self.p.line(25.0)
            if x == "":
                break
            lines.append(x)
        raw = "\n".join(lines)
        prefix = "=" + str(self.i)
        if not raw.startswith(prefix):
            raise RuntimeError(f"GTP rejected {s}: {raw}")
        return raw[len(prefix) :].strip()

    def reset_history(self, history):
        self.cmd("clear_board")
        side = 1
        for mv in history:
            self.cmd(
                f"play {'black' if side == 1 else 'white'} {go_coord(mv, self.n, self.engine != 'mohex')}"
            )
            side = -side

    def play(self, mv, side):
        self.cmd(
            f"play {'black' if side == 1 else 'white'} {go_coord(mv, self.n, self.engine != 'mohex')}"
        )

    def genmove(self, side):
        try:
            raw = self.cmd("genmove " + ("black" if side == 1 else "white"))
        except RuntimeError:
            if self.engine == "mohex":
                self.close()
                self._spawn()
                return "resign"
            raise
        if raw.strip().lower() == "resign":
            return "resign"
        return parse_go_coord(raw, self.n, self.engine != "mohex")

    def close(self):
        self.p.close("quit")


class StockfishEngine:
    def __init__(self, chess960=False):
        self.p = LineProc([RT / "stockfish/stockfish"])
        self.p.send("uci")
        self.p.until(lambda s: s == "uciok")
        self.p.send("setoption name Threads value 1")
        self.p.send("setoption name Hash value 16")
        self.p.send(
            f"setoption name UCI_Chess960 value {'true' if chess960 else 'false'}"
        )
        self.p.send("isready")
        self.p.until(lambda s: s == "readyok")

    def bestmove(self, fen, uci_moves, nodes=512):
        pos = f"position fen {fen}" + (
            f" moves {' '.join(uci_moves)}" if uci_moves else ""
        )
        self.p.send(pos)
        self.p.send(f"go nodes {nodes}")
        out = self.p.until(lambda s: s.startswith("bestmove "))
        return out[-1].split()[1]

    def close(self):
        self.p.close("quit")


class RapfiSearchEngine:
    def __init__(self, n, rule):
        self.n = n
        self.rule = rule
        self.p = LineProc(
            [RT / "rapfi_search/pbrain-rapfi-linux-clang-avx2"], cwd=RT / "rapfi_search"
        )
        self.p.send(f"START {n}")
        st = self.p.until(lambda s: s.startswith("OK") or s.startswith("ERROR"))
        if st[-1].startswith("ERROR"):
            raise RuntimeError(st[-1])
        self.p.send(f"INFO rule {rule}")
        self.p.send("INFO timeout_turn 60")
        self.p.send("INFO thread_num 1")

    def move(self, history):
        side = len(history) % 2
        self.p.send("BOARD")
        for i, a in enumerate(history):
            self.p.send(f"{a % self.n},{a // self.n},{1 if i % 2 == side else 2}")
        self.p.send("DONE")
        out = self.p.until(
            lambda s: bool(re.fullmatch(r"\d{1,2},\d{1,2}", s)) or s.startswith("ERROR")
        )
        if out[-1].startswith("ERROR"):
            raise RuntimeError(out[-1])
        x, y = map(int, out[-1].split(","))
        return y * self.n + x

    def close(self):
        self.p.close("END")


class RapfiNnueEval:
    def __init__(self):
        model = RT / "rapfi_nnue/mix9svqfreestyle_bsmix.bin.lz4"
        self.p = LineProc(
            [RT / "rapfi_nnue/pbrain-rapfi", "--quartz-eval", model],
            cwd=RT / "rapfi_nnue",
        )
        st = self.p.until(lambda s: not s.startswith("MESSAGE "))[-1]
        assert st.startswith("QZ_READY"), st
        self.seq = 0

    def evaluate(self, history):
        board = [0] * 225
        for ply, a in enumerate(history):
            board[a] = 1 if ply % 2 == 0 else 2
        self.seq += 1
        self.p.send(f"EVAL {self.seq} " + "".join(map(str, board)))
        raw = self.p.until(lambda s: not s.startswith("MESSAGE "))[-1]
        toks = raw.split()
        assert toks[0] == "QZ_RESULT" and len(toks) == 232
        vals = list(map(float, toks[4:]))
        pol = vals[3:]
        legal = [i for i, v in enumerate(board) if v == 0]
        best = max(legal, key=lambda i: (pol[i], -i))
        return best, pol, vals[0] - vals[1]

    def close(self):
        self.p.close("QUIT")


def pons_batch(histories):
    seqs = ["".join(str(a + 1) for a in h) for h in histories]
    r = subprocess.run(
        [str(RT / "pons/c4solver"), "-a", "-b", str(RT / "pons/7x6_small.book")],
        input="\n".join(seqs) + "\n",
        text=True,
        capture_output=True,
        timeout=60,
        env=ENV_CLEAN,
        check=True,
    )
    out = []
    for line in r.stdout.strip().splitlines():
        toks = line.split()
        vals = list(map(int, toks[1:]))
        legal = [i for i, v in enumerate(vals) if v != -1000]
        best_v = max(vals[i] for i in legal)
        best_set = {i for i in legal if vals[i] == best_v}
        out.append((best_v, best_set, vals))
    return out


_TTT_GAME = None
_TTT_CACHE = {}


def ttt_oracle_batch(histories):
    global _TTT_GAME
    if _TTT_GAME is None:
        if str(OPENSPIEL_SITE) not in sys.path:
            sys.path.insert(0, str(OPENSPIEL_SITE))
        import pyspiel

        _TTT_GAME = pyspiel.load_game("tic_tac_toe")
    g = _TTT_GAME
    cache = _TTT_CACHE

    def mm(st):
        if st.is_terminal():
            return int(st.returns()[0])
        k = str(st)
        if k in cache:
            return cache[k]
        vs = [mm(st.child(a)) for a in st.legal_actions()]
        ans = max(vs) if st.current_player() == 0 else min(vs)
        cache[k] = ans
        return ans

    out = []
    for hist in histories:
        st = g.new_initial_state()
        for a in hist:
            st.apply_action(a)
        cur = st.current_player()
        vals = {
            a: (mm(st.child(a)) if cur == 0 else -mm(st.child(a)))
            for a in st.legal_actions()
        }
        bv = max(vals.values())
        out.append((bv, {a for a, v in vals.items() if v == bv}, vals))
    return out


class Nn7Process:
    """Persistent GPY subprocess serving NN7_X1.pt inference over JSON lines (canonical engine_nohistory_all8)."""

    def __init__(self):
        code = f"""
import json, math, sys, numpy as np, torch
sys.path.insert(0, "{E.ROOT}")
from quartz.models_torch import AlphaZeroNet
from quartz.training_catalog import GAME_CONFIGS
from quartz.game_adapters import GomokuGameAdapter
torch.set_num_threads(1)
ck = torch.load("{RT / "nn7/NN7_X1.pt"}", map_location="cpu", weights_only=True)
w = ck.get("model_state_dict", ck)
cfg = dict(GAME_CONFIGS["gomoku7"])
for k in ("blocks","filters","vh","ch","board","actions"):
    if k in ck.get("cfg", {{}}): cfg[k] = ck["cfg"][k]
layers = {{int(k.split(".")[1]) for k in w if k.startswith("tower.") and k.split(".")[1].isdigit()}}
if layers and "blocks" not in ck.get("cfg", {{}}): cfg["blocks"] = max(layers) + 1
m = AlphaZeroNet(cfg); m.load_state_dict(w, strict=True); m.eval()
print("READY", flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line or line == "QUIT":
        break
    h = json.loads(line)
    ad = GomokuGameAdapter(7, 4, variant="gomoku7")
    for a in h:
        ad.apply_move(a)
    leg = ad.legal_moves()
    arr = np.asarray(ad._board)
    enc = np.zeros((17, 49), dtype=np.float32)
    for t in range(8):
        enc[2 * t] = (arr == ad._player)
        enc[2 * t + 1] = ((arr != 0) & (arr != ad._player))
    if ad._player == 1:
        enc[16] = 1.0
    with torch.inference_mode():
        logits, val = m(torch.from_numpy(enc.reshape(1, 17, 7, 7)))
        probs = torch.softmax(logits[0, leg], dim=0).tolist()
    pol = {{str(a): float(p) for a, p in zip(leg, probs)}}
    best = max(leg, key=lambda i: (pol[str(i)], -i))
    print(json.dumps(dict(best=best, val=float(val.item()), pol=pol)), flush=True)
"""
        self.p = LineProc([GPY, "-u", "-c", code])
        st = self.p.line(30.0)
        assert st == "READY", st

    def eval_one(self, hist):
        self.p.send(json.dumps(hist))
        return json.loads(self.p.line(20.0))

    def close(self):
        self.p.close("QUIT")


def nn7_eval_batch(histories):
    proc = Nn7Process()
    try:
        return [proc.eval_one(h) for h in histories]
    finally:
        proc.close()


def abinitio_probe_choices(lane, rows, out_dir):
    """Run teacher-free AbInitio w8/w16 Gen 3 under QUARTZ165_V5_EB=1 at N=32 on test roots."""
    if lane not in E.ABINITIO8_165:
        return None, None
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY165, b165, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    m8 = str(E.abinitio_model(lane, 8, 3))
    m16 = str(E.abinitio_model(lane, 16, 3))
    nat = E.Native(out_dir / f"probe_ab_{lane}.jsonl")
    mv8, mv16 = [], []
    try:
        for row in rows:
            sd = E.L.stable_seed("origin159", "eval", lane, row["id"], 32)
            nat.open(lane, row["history"], features=False)
            mv8.append(int(nat.fixed(m8, 32, sd)["chosen"]["move_id"]))
            mv16.append(int(nat.fixed(m16, 32, sd)["chosen"]["move_id"]))
            nat.forget()
    finally:
        nat.close()
    return mv8, mv16


def run_probe():
    """C06 segregated probe: V2_frozen, V5eb_rep164 (CN Go), V5eb_rep165, and AbInitio_w{8,16}_G3 across all 8 engines."""
    t0, c0 = time.perf_counter(), time.process_time()
    out_dir = E.RUN / "external165"
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = E.RUN / "learning165" / "eval165"
    results = {}

    def load_choices(lane, k_roots):
        meta = E.read(eval_dir / f"{lane}.json")
        a = np.load(eval_dir / f"{lane}.npz")
        rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt")
        )[:k_roots]
        k_fz = meta["models"].index("frozen")
        k_rp = (
            meta["models"].index("repaired") if "repaired" in meta["models"] else k_fz
        )
        k_r164 = (
            meta["models"].index("repaired164")
            if "repaired164" in meta["models"]
            else None
        )
        mv_v2 = [int(a["test__chosen_last"][k_fz, 0, i]) for i in range(k_roots)]
        mv_hyb = [int(a["test__chosen_hybrid"][k_rp, 0, i]) for i in range(k_roots)]
        mv_v5eb = [int(a["test__chosen_eb"][k_rp, 0, i]) for i in range(k_roots)]
        mv_r164 = (
            [int(a["test__chosen_eb"][k_r164, 0, i]) for i in range(k_roots)]
            if k_r164 is not None
            else None
        )
        mv_ab8, mv_ab16 = abinitio_probe_choices(lane, rows, out_dir)
        return rows, mv_v2, mv_hyb, mv_v5eb, mv_r164, mv_ab8, mv_ab16

    # 1. OpenSpiel exact TicTacToe oracle (64 roots)
    rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices("tictactoe", 64)
    oracles = ttt_oracle_batch([r["history"] for r in rows])
    results["open_spiel__tictactoe"] = dict(
        engine="open_spiel",
        family="tictactoe",
        lane="tictactoe",
        roots=64,
        metric="exact_optimal_move_rate",
        V2_frozen=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_v2, oracles)])
        ),
        V5_rep165=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_hyb, oracles)])
        ),
        V5eb_rep165=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_v5eb, oracles)])
        ),
        AbInitio_w8_G3=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_ab8, oracles)])
        ),
        AbInitio_w16_G3=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_ab16, oracles)])
        ),
    )

    # 2. Pons exact Connect4 solver (64 roots)
    rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices(
        "gravity_connect4", 64
    )
    oracles = pons_batch([r["history"] for r in rows])
    results["pons__gravity_connect4"] = dict(
        engine="pons",
        family="connect4",
        lane="gravity_connect4",
        roots=64,
        metric="exact_optimal_move_rate",
        V2_frozen=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_v2, oracles)])
        ),
        V5_rep165=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_hyb, oracles)])
        ),
        V5eb_rep165=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_v5eb, oracles)])
        ),
        AbInitio_w8_G3=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_ab8, oracles)])
        ),
        AbInitio_w16_G3=float(
            np.mean([m in bset for m, (_, bset, _) in zip(mv_ab16, oracles)])
        ),
        V2_wdl_regret=float(
            np.mean(
                [
                    (1 if bv > 0 else -1 if bv < 0 else 0)
                    - (1 if vs[m] > 0 else -1 if vs[m] < 0 else 0)
                    for m, (bv, _, vs) in zip(mv_v2, oracles)
                ]
            )
        ),
        V5eb_wdl_regret=float(
            np.mean(
                [
                    (1 if bv > 0 else -1 if bv < 0 else 0)
                    - (1 if vs[m] > 0 else -1 if vs[m] < 0 else 0)
                    for m, (bv, _, vs) in zip(mv_v5eb, oracles)
                ]
            )
        ),
        AbInitio_w16_wdl_regret=float(
            np.mean(
                [
                    (1 if bv > 0 else -1 if bv < 0 else 0)
                    - (1 if vs[m] > 0 else -1 if vs[m] < 0 else 0)
                    for m, (bv, _, vs) in zip(mv_ab16, oracles)
                ]
            )
        ),
    )

    # 3. Stockfish UCI (chess & chess960, 32 roots each)
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.protocol_log("lifetime")
    E.bind_binary(
        E.BINARY165, b165, kernel="transposed", extra_env={"QUARTZ165_V5_EB": "1"}
    )
    for lane in ("chess", "chess960"):
        rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices(lane, 32)
        sf = StockfishEngine(chess960=(lane == "chess960"))
        nat = E.Native(out_dir / f"probe_{lane}_nat.jsonl")
        ag2 = agh = age = ag8 = ag16 = 0
        try:
            for i, row in enumerate(rows):
                st0 = nat.open(lane, [], features=False)
                fen0 = st0["metadata"]["fen"]
                uci_hist = []
                cur = st0
                for mv in row["history"]:
                    w = next(x["wire"] for x in cur["legal"] if x["move_id"] == mv)
                    uci_hist.append(w)
                    cur = nat.step(mv)
                sf_best = sf.bestmove(fen0, uci_hist, nodes=512)
                w_map = {x["move_id"]: x["wire"] for x in cur["legal"]}
                ag2 += int(w_map.get(mv_v2[i]) == sf_best)
                agh += int(w_map.get(mv_hyb[i]) == sf_best)
                age += int(w_map.get(mv_v5eb[i]) == sf_best)
                if mv_ab8 is not None:
                    ag8 += int(w_map.get(mv_ab8[i]) == sf_best)
                    ag16 += int(w_map.get(mv_ab16[i]) == sf_best)
                nat.forget()
        finally:
            sf.close()
            nat.close()
        rec = dict(
            engine="stockfish",
            family="chess",
            lane=lane,
            roots=32,
            metric="top1_agreement",
            V2_frozen=ag2 / 32.0,
            V5_rep165=agh / 32.0,
            V5eb_rep165=age / 32.0,
        )
        if mv_ab8 is not None:
            rec.update(AbInitio_w8_G3=ag8 / 32.0, AbInitio_w16_G3=ag16 / 32.0)
        results[f"stockfish__{lane}"] = rec

    # 4. MoHex GTP (hex5, 32 roots)
    rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices("hex5", 32)
    mh = GtpEngine("mohex", 5)
    ag2 = agh = age = ag8 = ag16 = valid_mh = 0
    try:
        for i, row in enumerate(rows):
            mh.reset_history(row["history"])
            side = 1 if len(row["history"]) % 2 == 0 else -1
            bm = mh.genmove(side)
            if bm == "resign" or bm is None:
                continue
            valid_mh += 1
            ag2 += int(mv_v2[i] == bm)
            agh += int(mv_hyb[i] == bm)
            age += int(mv_v5eb[i] == bm)
            ag8 += int(mv_ab8[i] == bm)
            ag16 += int(mv_ab16[i] == bm)
    finally:
        mh.close()
    denom_mh = max(1, valid_mh)
    results["mohex__hex5"] = dict(
        engine="mohex",
        family="hex",
        lane="hex5",
        roots=32,
        valid_non_resign_roots=valid_mh,
        metric="top1_agreement",
        V2_frozen=ag2 / denom_mh,
        V5_rep165=agh / denom_mh,
        V5eb_rep165=age / denom_mh,
        AbInitio_w8_G3=ag8 / denom_mh,
        AbInitio_w16_G3=ag16 / denom_mh,
    )

    # 5. GNU Go GTP (go9_jp, go9_cn, go13_jp, go13_cn, 24 roots each; komi 7.5)
    for lane, n_b, rule in (
        ("go9_jp", 9, "--japanese-rules"),
        ("go9_cn", 9, "--chinese-rules"),
        ("go13_jp", 13, "--japanese-rules"),
        ("go13_cn", 13, "--chinese-rules"),
    ):
        rows, mv_v2, mv_hyb, mv_v5eb, mv_r164, mv_ab8, mv_ab16 = load_choices(lane, 24)
        gg = GtpEngine("gnugo", n_b, rule=rule)
        ag2 = agh = age = ag164 = ag8 = ag16 = 0
        pass2 = pass_eb = pass164 = pass_gg = pass8 = pass16 = 0
        mid_cnt = mid_p2 = mid_peb = mid_p164 = mid_pgg = 0
        pass_id = n_b * n_b
        cut = CN_MID_CUT[lane]
        try:
            for i, row in enumerate(rows):
                gg.reset_history(row["history"])
                side = 1 if len(row["history"]) % 2 == 0 else -1
                bm = gg.genmove(side)
                ag2 += int(mv_v2[i] == bm)
                agh += int(mv_hyb[i] == bm)
                age += int(mv_v5eb[i] == bm)
                pass2 += int(mv_v2[i] == pass_id)
                pass_eb += int(mv_v5eb[i] == pass_id)
                pass_gg += int(bm == pass_id)
                is_mid = len(row["history"]) < cut
                if is_mid:
                    mid_cnt += 1
                    mid_p2 += int(mv_v2[i] == pass_id)
                    mid_peb += int(mv_v5eb[i] == pass_id)
                    mid_pgg += int(bm == pass_id)
                if mv_r164 is not None:
                    ag164 += int(mv_r164[i] == bm)
                    pass164 += int(mv_r164[i] == pass_id)
                    if is_mid:
                        mid_p164 += int(mv_r164[i] == pass_id)
                if mv_ab8 is not None:
                    ag8 += int(mv_ab8[i] == bm)
                    ag16 += int(mv_ab16[i] == bm)
                    pass8 += int(mv_ab8[i] == pass_id)
                    pass16 += int(mv_ab16[i] == pass_id)
        finally:
            gg.close()
        rec = dict(
            engine="gnugo",
            family="go",
            lane=lane,
            roots=24,
            midgame_roots=mid_cnt,
            metric="top1_agreement",
            V2_frozen=ag2 / 24.0,
            V5_rep165=agh / 24.0,
            V5eb_rep165=age / 24.0,
            pass_rate_V2=pass2 / 24.0,
            pass_rate_V5eb=pass_eb / 24.0,
            pass_rate_gnugo=pass_gg / 24.0,
            midgame_pass_V2=mid_p2 / max(1, mid_cnt),
            midgame_pass_V5eb=mid_peb / max(1, mid_cnt),
            midgame_pass_gnugo=mid_pgg / max(1, mid_cnt),
        )
        if mv_r164 is not None:
            rec.update(
                V5eb_rep164=ag164 / 24.0,
                pass_rate_V5eb_rep164=pass164 / 24.0,
                midgame_pass_V5eb_rep164=mid_p164 / max(1, mid_cnt),
            )
        if mv_ab8 is not None:
            rec.update(
                AbInitio_w8_G3=ag8 / 24.0,
                AbInitio_w16_G3=ag16 / 24.0,
                pass_rate_AbInitio_w8=pass8 / 24.0,
                pass_rate_AbInitio_w16=pass16 / 24.0,
            )
        results[f"gnugo__{lane}"] = rec

    # 6. Rapfi search (Gomocup: gomoku9, gomoku15_std, gomoku15_renju, gomoku15_free, gomoku15_omok, 24 roots each)
    for lane, n_b, rule in (
        ("gomoku9", 9, 0),
        ("gomoku15_std", 15, 1),
        ("gomoku15_renju", 15, 4),
        ("gomoku15_free", 15, 0),
        ("gomoku15_omok", 15, 0),
    ):
        rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices(lane, 24)
        rf = RapfiSearchEngine(n_b, rule)
        ag2 = agh = age = ag8 = ag16 = 0
        try:
            for i, row in enumerate(rows):
                bm = rf.move(row["history"])
                ag2 += int(mv_v2[i] == bm)
                agh += int(mv_hyb[i] == bm)
                age += int(mv_v5eb[i] == bm)
                if mv_ab8 is not None:
                    ag8 += int(mv_ab8[i] == bm)
                    ag16 += int(mv_ab16[i] == bm)
        finally:
            rf.close()
        rec = dict(
            engine="rapfi_search",
            family="gomoku",
            lane=lane,
            roots=24,
            metric="top1_agreement",
            V2_frozen=ag2 / 24.0,
            V5_rep165=agh / 24.0,
            V5eb_rep165=age / 24.0,
        )
        if mv_ab8 is not None:
            rec.update(AbInitio_w8_G3=ag8 / 24.0, AbInitio_w16_G3=ag16 / 24.0)
        results[f"rapfi_search__{lane}"] = rec

    # 7. Rapfi NNUE (--quartz-eval: rapfi15 & gomoku15_free, 64 roots each)
    rn = RapfiNnueEval()
    try:
        for lane in ("rapfi15", "gomoku15_free"):
            rows, mv_v2, mv_hyb, mv_v5eb, _, _, _ = load_choices(lane, 64)
            p2, ph, pe = [], [], []
            ag2 = agh = age = 0
            for i, row in enumerate(rows):
                bm, pol, _ = rn.evaluate(row["history"])
                ag2 += int(mv_v2[i] == bm)
                agh += int(mv_hyb[i] == bm)
                age += int(mv_v5eb[i] == bm)
                p2.append(pol[mv_v2[i]])
                ph.append(pol[mv_hyb[i]])
                pe.append(pol[mv_v5eb[i]])
            results[f"rapfi_nnue__{lane}"] = dict(
                engine="rapfi_nnue",
                family="gomoku",
                lane=lane,
                roots=64,
                metric="nnue_policy_mass_and_top1",
                V2_frozen=float(np.mean(p2)),
                V5_rep165=float(np.mean(ph)),
                V5eb_rep165=float(np.mean(pe)),
                top1_V2=ag2 / 64.0,
                top1_V5=agh / 64.0,
                top1_V5eb=age / 64.0,
            )
    finally:
        rn.close()

    # 8. NN7_X1 specialist CNN (gomoku7, 64 roots)
    rows, mv_v2, mv_hyb, mv_v5eb, _, mv_ab8, mv_ab16 = load_choices("gomoku7", 64)
    nn7_res = nn7_eval_batch([r["history"] for r in rows])
    results["nn7__gomoku7"] = dict(
        engine="nn7",
        family="gomoku",
        lane="gomoku7",
        roots=64,
        metric="nn7_policy_mass_and_top1",
        V2_frozen=float(np.mean([r["pol"][str(m)] for m, r in zip(mv_v2, nn7_res)])),
        V5_rep165=float(np.mean([r["pol"][str(m)] for m, r in zip(mv_hyb, nn7_res)])),
        V5eb_rep165=float(
            np.mean([r["pol"][str(m)] for m, r in zip(mv_v5eb, nn7_res)])
        ),
        AbInitio_w8_G3=float(
            np.mean([r["pol"][str(m)] for m, r in zip(mv_ab8, nn7_res)])
        ),
        AbInitio_w16_G3=float(
            np.mean([r["pol"][str(m)] for m, r in zip(mv_ab16, nn7_res)])
        ),
        top1_V2=float(np.mean([m == r["best"] for m, r in zip(mv_v2, nn7_res)])),
        top1_V5=float(np.mean([m == r["best"] for m, r in zip(mv_hyb, nn7_res)])),
        top1_V5eb=float(np.mean([m == r["best"] for m, r in zip(mv_v5eb, nn7_res)])),
        top1_AbInitio_w8=float(
            np.mean([m == r["best"] for m, r in zip(mv_ab8, nn7_res)])
        ),
        top1_AbInitio_w16=float(
            np.mean([m == r["best"] for m, r in zip(mv_ab16, nn7_res)])
        ),
    )

    engines_used = sorted({v["engine"] for v in results.values()})
    families_used = sorted({v["family"] for v in results.values()})
    repaired_cells = [v for v in results.values() if v["lane"] in E.REPAIR16]
    ab_cells = [v for v in results.values() if "AbInitio_w16_G3" in v]
    rep_mean_v2 = float(np.mean([v["V2_frozen"] for v in repaired_cells]))
    rep_mean_v5eb = float(np.mean([v["V5eb_rep165"] for v in repaired_cells]))
    all_mean_v2 = float(np.mean([v["V2_frozen"] for v in results.values()]))
    all_mean_v5eb = float(np.mean([v["V5eb_rep165"] for v in results.values()]))

    out = dict(
        schema="origin165_hetero_external_probe/v1",
        diagnostic_only=True,
        segregation_note="Strictly segregated from native equal-CPU G1-G7 gate criteria and MathHarness165 empirical scores",
        engines_used=engines_used,
        families_covered=families_used,
        cells=results,
        aggregate=dict(
            repaired_cells_count=len(repaired_cells),
            repaired_mean_V2_frozen=rep_mean_v2,
            repaired_mean_V5eb_rep165=rep_mean_v5eb,
            repaired_gain_V5eb_minus_V2=rep_mean_v5eb - rep_mean_v2,
            all_cells_mean_V2_frozen=all_mean_v2,
            all_cells_mean_V5eb_rep165=all_mean_v5eb,
            all_gain_V5eb_minus_V2=all_mean_v5eb - all_mean_v2,
            abinitio_cells_count=len(ab_cells),
            abinitio_mean_w8=float(np.mean([v["AbInitio_w8_G3"] for v in ab_cells])),
            abinitio_mean_w16=float(np.mean([v["AbInitio_w16_G3"] for v in ab_cells])),
        ),
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(out_dir / "HETERO_PROBE165.json", out)
    print(
        "HETERO_PROBE165_DONE",
        f"engines={len(engines_used)} fams={len(families_used)}",
        f"rep_V2={rep_mean_v2:.4f} rep_V5eb={rep_mean_v5eb:.4f} delta={rep_mean_v5eb - rep_mean_v2:+.4f}",
        f"ab8={out['aggregate']['abinitio_mean_w8']:.4f} ab16={out['aggregate']['abinitio_mean_w16']:.4f}",
        flush=True,
    )


def play_external_match(lane, engine_name, arm_label, env, model_path, openings):
    """Play paired first/second games against an external engine on fixed openings."""
    b165 = E.read(E.RUN / "native165" / "BUILD165.json")["sha256"]
    E.protocol_log("lifetime")
    E.bind_binary(E.BINARY165, b165, kernel="transposed", extra_env=env)
    out_dir = E.RUN / "external165" / "match_logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    nat = E.Native(out_dir / f"{lane}_{engine_name}_{arm_label}.jsonl")
    max_plies = (
        9
        if lane == "tictactoe"
        else 42
        if lane == "gravity_connect4"
        else 25
        if lane == "hex5"
        else 160
        if lane.startswith("go")
        else 180
        if lane.startswith("chess")
        else 120
    )
    is_go = E.family(lane) == "go"
    pass_id = E.model_identity(E.frozen_model(lane))["n_actions"] - 1 if is_go else -1
    mid_cut = CN_MID_CUT.get(lane, 0)

    ext = None
    if engine_name == "stockfish":
        ext = StockfishEngine(chess960=(lane == "chess960"))
    elif engine_name == "mohex":
        ext = GtpEngine("mohex", 5)
    elif engine_name == "gnugo":
        n_b = int(lane[2:].split("_")[0])
        rule = "--chinese-rules" if lane.endswith("_cn") else "--japanese-rules"
        ext = GtpEngine("gnugo", n_b, rule=rule)
    elif engine_name == "rapfi_search":
        n_b = 9 if lane == "gomoku9" else 15
        rule = 1 if lane == "gomoku15_std" else 4 if lane == "gomoku15_renju" else 0
        ext = RapfiSearchEngine(n_b, rule)
    elif engine_name == "rapfi_nnue":
        ext = RapfiNnueEval()
    elif engine_name == "nn7":
        ext = Nn7Process()

    wins = draws = losses = censored = 0
    own_moves = own_passes = own_mid_moves = own_mid_passes = 0
    try:
        for oi, op_hist in enumerate(openings):
            for own_first in (True, False):
                fen0 = None
                uci_hist = []
                if engine_name == "stockfish":
                    st0 = nat.open(lane, [], features=False)
                    fen0 = st0["metadata"]["fen"]
                    cur = st0
                    for mv in op_hist:
                        uci_hist.append(
                            next(x["wire"] for x in cur["legal"] if x["move_id"] == mv)
                        )
                        cur = nat.step(mv, features=False)
                    st = cur
                else:
                    st = nat.open(lane, list(op_hist), features=False)
                if engine_name in ("mohex", "gnugo"):
                    ext.reset_history(op_hist)
                own_side = 1 if own_first else -1
                plies = len(op_hist)
                ext_resigned = False
                while not st["terminal"] and plies < max_plies:
                    cur_side = st["current_player"]
                    if cur_side == own_side:
                        sr = nat.fixed(
                            str(model_path),
                            32,
                            E.seed(
                                "ext_game165", lane, arm_label, oi, own_first, plies
                            ),
                        )
                        mv = int(sr["chosen"]["move_id"])
                        own_moves += 1
                        if is_go and mv == pass_id:
                            own_passes += 1
                        if is_go and plies < mid_cut:
                            own_mid_moves += 1
                            if mv == pass_id:
                                own_mid_passes += 1
                    else:
                        if engine_name == "open_spiel":
                            _, bset, _ = ttt_oracle_batch([st["history"]])[0]
                            mv = min(bset)
                        elif engine_name == "pons":
                            _, bset, _ = pons_batch([st["history"]])[0]
                            mv = min(bset)
                        elif engine_name == "stockfish":
                            w_best = ext.bestmove(fen0, uci_hist, nodes=256)
                            mv = next(
                                x["move_id"] for x in st["legal"] if x["wire"] == w_best
                            )
                        elif engine_name in ("mohex", "gnugo"):
                            mv = ext.genmove(cur_side)
                            if mv == "resign":
                                ext_resigned = True
                                break
                            if mv is None or mv not in {
                                x["move_id"] for x in st["legal"]
                            }:
                                mv = st["legal"][0]["move_id"]
                        elif engine_name == "rapfi_search":
                            mv = ext.move(st["history"])
                        elif engine_name == "rapfi_nnue":
                            mv, _, _ = ext.evaluate(st["history"])
                        elif engine_name == "nn7":
                            mv = int(ext.eval_one(st["history"])["best"])
                    if engine_name == "stockfish":
                        uci_hist.append(
                            next(x["wire"] for x in st["legal"] if x["move_id"] == mv)
                        )
                    elif engine_name in ("mohex", "gnugo") and cur_side == own_side:
                        ext.play(mv, cur_side)
                    st = nat.step(mv, features=False)
                    plies += 1
                if ext_resigned:
                    wins += 1
                elif st["terminal"]:
                    out_first = int(st["outcome_first"])
                    my_out = out_first * own_side
                    if my_out > 0:
                        wins += 1
                    elif my_out < 0:
                        losses += 1
                    else:
                        draws += 1
                else:
                    censored += 1
                nat.forget()
    finally:
        nat.close()
        if ext is not None:
            ext.close()
    comp = wins + draws + losses
    score = (wins + 0.5 * draws) / comp if comp > 0 else 0.5
    rec = dict(
        wins=wins,
        draws=draws,
        losses=losses,
        censored=censored,
        completed=comp,
        score=score,
    )
    if is_go:
        rec.update(
            own_pass_rate=own_passes / max(1, own_moves),
            own_midgame_pass_rate=own_mid_passes / max(1, own_mid_moves),
            own_mid_moves=own_mid_moves,
        )
    return rec


def run_games():
    """C09 segregated external-opponent terminal matches across all 6 families / 8 engines."""
    t0, c0 = time.perf_counter(), time.process_time()
    out_dir = E.RUN / "external165"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("tictactoe", "open_spiel", 6, True, False),
        ("gravity_connect4", "pons", 4, True, False),
        ("chess", "stockfish", 4, True, False),
        ("hex5", "mohex", 4, True, False),
        ("go9_cn", "gnugo", 4, True, True),
        ("go13_cn", "gnugo", 4, False, True),
        ("go9_jp", "gnugo", 4, True, False),
        ("gomoku7", "nn7", 6, True, False),
        ("gomoku15_omok", "rapfi_search", 4, True, False),
        ("gomoku15_std", "rapfi_search", 4, False, False),
        ("rapfi15", "rapfi_nnue", 6, False, False),
    ]
    matches = {}
    for lane, eng, n_op, has_ab, has_r164 in specs:
        rows = json.load(
            gzip.open(E.OUT159 / "data" / lane / "test.rows.json.gz", "rt")
        )[:n_op]
        openings = [r["history"] for r in rows]
        r_v2 = play_external_match(
            lane,
            eng,
            "V2_frozen",
            {"QUARTZ161_V2": "1"},
            E.frozen_model(lane),
            openings,
        )
        r_v5eb = play_external_match(
            lane,
            eng,
            "V5eb_rep165",
            {"QUARTZ165_V5_EB": "1"},
            E.repaired_model(lane),
            openings,
        )
        cell = dict(
            engine=eng,
            family=E.family(lane),
            lane=lane,
            openings=n_op,
            V2_frozen=r_v2,
            V5eb_rep165=r_v5eb,
            delta=r_v5eb["score"] - r_v2["score"],
        )
        extra = ""
        if has_r164:
            r_164 = play_external_match(
                lane,
                eng,
                "V5eb_rep164",
                {"QUARTZ165_V5_EB": "1"},
                E.repaired164_model(lane),
                openings,
            )
            cell["V5eb_rep164"] = r_164
            cell["delta_vs_rep164"] = r_v5eb["score"] - r_164["score"]
            extra += f" R164={r_164['score']:.3f}(midp={r_164.get('own_midgame_pass_rate', 0):.3f})"
        if has_ab:
            r_ab = play_external_match(
                lane,
                eng,
                "AbInitio_w16_G3",
                {"QUARTZ165_V5_EB": "1"},
                E.abinitio_model(lane, 16, 3),
                openings,
            )
            cell["AbInitio_w16_G3"] = r_ab
            extra += f" Ab16={r_ab['score']:.3f}({r_ab['wins']}/{r_ab['draws']}/{r_ab['losses']})"
        matches[f"{eng}__{lane}"] = cell
        print(
            f"HETERO_GAME165 {eng:12s} {lane:16s} V2={r_v2['score']:.3f} ({r_v2['wins']}/{r_v2['draws']}/{r_v2['losses']}) "
            f"V5eb={r_v5eb['score']:.3f} ({r_v5eb['wins']}/{r_v5eb['draws']}/{r_v5eb['losses']}) delta={r_v5eb['score'] - r_v2['score']:+.3f}{extra}",
            flush=True,
        )
    mean_v2 = float(np.mean([v["V2_frozen"]["score"] for v in matches.values()]))
    mean_v5eb = float(np.mean([v["V5eb_rep165"]["score"] for v in matches.values()]))
    ab_cells = [
        v["AbInitio_w16_G3"] for v in matches.values() if "AbInitio_w16_G3" in v
    ]
    out = dict(
        schema="origin165_hetero_external_games/v1",
        diagnostic_only=True,
        segregation_note="Strictly segregated from native equal-CPU G6 gate criteria and MathHarness165 empirical scores",
        engines_used=sorted({v["engine"] for v in matches.values()}),
        families_covered=sorted({v["family"] for v in matches.values()}),
        matches=matches,
        aggregate=dict(
            mean_V2_frozen=mean_v2,
            mean_V5eb_rep165=mean_v5eb,
            delta=mean_v5eb - mean_v2,
            abinitio_w16_mean_score=float(np.mean([x["score"] for x in ab_cells])),
            abinitio_w16_total_wins=sum(x["wins"] for x in ab_cells),
            abinitio_w16_total_draws=sum(x["draws"] for x in ab_cells),
            abinitio_w16_families_with_points=sorted(
                {
                    v["family"]
                    for v in matches.values()
                    if "AbInitio_w16_G3" in v
                    and (v["AbInitio_w16_G3"]["wins"] + v["AbInitio_w16_G3"]["draws"])
                    > 0
                }
            ),
        ),
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(out_dir / "HETERO_GAMES165.json", out)
    print(
        "HETERO_GAMES165_DONE",
        f"V2={mean_v2:.3f} V5eb={mean_v5eb:.3f} delta={mean_v5eb - mean_v2:+.3f} Ab16={out['aggregate']['abinitio_w16_mean_score']:.3f}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("probe", "games"), required=True)
    args = parser.parse_args()
    if args.mode == "probe":
        run_probe()
    else:
        run_games()


if __name__ == "__main__":
    main()
