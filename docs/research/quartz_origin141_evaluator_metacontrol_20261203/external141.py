from checkpoint141 import *
from metrics141 import load, check
from collections import Counter, defaultdict
from functools import lru_cache
import os, re, select, time, statistics

P = read(D / "PLAN141.json")
E = read(D / "ENGINES141.json")
BIN = RUN / "mcts_demo141"
for k, v in E["external"].items():
    assert sha(v["path"]) == v["sha256"], k
asset = ROOT.parent / "quartz_multigame_assets_20261130"
sys.path.append(str(asset / "venv/lib/python3.12/site-packages"))
import pyspiel


def replay(game, h):
    s = game.new_initial_state()
    for a in h:
        assert not s.is_terminal() and a in s.legal_actions(), (game, h, a)
        s.apply_action(a)
    return s


def minimax(s):
    if s.is_terminal():
        return None

    def f(t, i):
        if t.is_terminal():
            return int(t.returns()[i])
        return (
            max(f(t.child(a), i) for a in t.legal_actions())
            if t.current_player() == i
            else min(f(t.child(a), i) for a in t.legal_actions())
        )

    i = s.current_player()
    return [f(s.child(a), i) for a in s.legal_actions()]


def ext(name):
    return Path(E["external"][name]["path"])


def gtp(exe, args, cmds, cwd):
    wire = "".join(f"{i + 1} {c}\n" for i, c in enumerate(cmds))
    t = time.monotonic_ns()
    p = subprocess.run(
        [str(exe), *args],
        input=wire,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        timeout=20,
    )
    out = {
        int(m.group(2)): (m.group(1), m.group(3).strip())
        for m in re.finditer(
            r"(?ms)^([=?])(\d+)[ \t]*([^\n]*(?:\n(?!\n)[^\n]*)*)\n\n", p.stdout
        )
    }
    assert p.returncode == 0 and all(
        i in out and out[i][0] == "=" for i in range(1, len(cmds) + 1)
    ), (p.returncode, p.stdout[-1500:], p.stderr[-700:], out)
    return out, dict(
        wire=wire, stdout=p.stdout, stderr=p.stderr, wall_ns=time.monotonic_ns() - t
    )


def coord(a, n, skip_i):
    if a == n * n:
        return "pass"
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ" if skip_i else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[a % n] + str(a // n + 1)


def parse_coord(s, n, skip_i):
    s = s.strip().upper()
    if s == "PASS":
        return n * n
    if s == "RESIGN":
        return None
    m = re.fullmatch(r"([A-Z])(\d+)", s)
    assert m, s
    letters = "ABCDEFGHJKLMNOPQRSTUVWXYZ" if skip_i else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    x = letters.index(m[1])
    y = int(m[2]) - 1
    assert 0 <= x < n and 0 <= y < n
    return y * n + x


def gnu(r):
    n = int(r["lane"][2:].split("_")[0])
    h = r["history"]
    cmds = ["name", f"boardsize {n}", "clear_board", "komi 7.5"]
    cmds += [
        f"play {'black' if i % 2 == 0 else 'white'} {coord(a, n, True)}"
        for i, a in enumerate(h)
    ]
    cmds += [f"genmove {'black' if len(h) % 2 == 0 else 'white'}", "quit"]
    out, raw = gtp(
        ext("gnugo"),
        ["--mode", "gtp", "--chinese-rules", "--level", "1", "--seed", "141"],
        cmds,
        RUN,
    )
    a = parse_coord(out[len(cmds) - 1][1], n, True)
    return dict(
        engine="GNU Go 3.8",
        status="OK" if a in r["legal"] else "RESIGN_OR_INCOMPATIBLE",
        best=a,
        raw=raw,
        scope="finite GTP level1, Chinese scoring only; not exact and superko implementation may differ",
    )


def mohex(r):
    h = r["history"]
    cmds = [
        "name",
        "boardsize 5",
        "clear_board",
        "param_mohex max_games 128",
        "param_mohex max_time 1",
        "param_mohex num_threads 1",
    ]
    cmds += [
        f"play {'b' if i % 2 == 0 else 'w'} {coord(a, 5, False)}"
        for i, a in enumerate(h)
    ]
    cmds += [f"genmove {'b' if len(h) % 2 == 0 else 'w'}", "quit"]
    folder = RUN / "mohex_reference"
    folder.mkdir(exist_ok=True)
    out, raw = gtp(ext("mohex"), [], cmds, folder)
    assert out[1][1] == "MoHex"
    a = parse_coord(out[len(cmds) - 1][1], 5, False)
    return dict(
        engine="MoHex 2.0.CMake",
        status="OK" if a in r["legal"] else "RESIGN_OR_INCOMPATIBLE",
        best=a,
        raw=raw,
        scope="bounded finite search, no exact WDL claim",
    )


class UCI:
    def __init__(self, p):
        self.p = subprocess.Popen(
            [str(p)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.buf = b""
        self.log = []

    def send(self, s):
        self.log.append("> " + s)
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def until(self, fn, sec=8):
        end = time.monotonic() + sec
        ans = []
        while time.monotonic() < end:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                s = line.decode(errors="replace").strip()
                self.log.append(s)
                ans.append(s)
                if fn(s):
                    return ans
            ready, _, _ = select.select(
                [self.p.stdout], [], [], max(0, end - time.monotonic())
            )
            if not ready:
                break
            data = os.read(self.p.stdout.fileno(), 65536)
            if not data:
                break
            self.buf += data
        raise RuntimeError(("UCI_TIMEOUT_OR_EOF", ans[-10:]))

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            self.p.kill()
            self.p.wait()


def fish(r):
    is960 = r["lane"] == "chess960"
    # Actual native state replay through the server; FEN reference is a finite
    # snapshot, not an authoritative repetition-sensitive certificate.
    q = dict(cmd="chess_state", game=r["lane"], chess960_index=137 if is960 else 518)
    cmds = [q]
    state = None
    # Native --server accepts chess_apply as a JSON-line stateless request.
    p = subprocess.Popen(
        [str(BIN), "--server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:

        def request(z):
            p.stdin.write(json.dumps(z) + "\n")
            p.stdin.flush()
            a = json.loads(p.stdout.readline())
            assert a["status"] == "ok", a
            return a

        state = request(q)
        for m in r["history_debug"]:
            assert m in state["legal_moves"], (m, state)
            state = request(
                dict(
                    cmd="chess_apply",
                    game=r["lane"],
                    fen=state["fen"],
                    move_uci=m,
                    chess_history_hashes=state.get("history_hashes", []),
                )
            )
        assert set(state["legal_moves"]) == set(r["legal_debug"]), (
            "native FEN/legality mismatch",
            state,
            r["legal_debug"],
        )
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    f = UCI(ext("stockfish"))
    start = time.monotonic_ns()
    try:
        f.send("uci")
        f.until(lambda s: s == "uciok")
        f.send("setoption name Threads value 1")
        f.send("setoption name Hash value 16")
        f.send("setoption name UCI_Chess960 value " + ("true" if is960 else "false"))
        f.send("isready")
        f.until(lambda s: s == "readyok")
        f.send("position fen " + state["fen"])
        f.send("go nodes 512")
        out = f.until(lambda s: s.startswith("bestmove "))
        best = out[-1].split()[1]
        return dict(
            engine="Stockfish 16",
            status="OK" if best in r["legal_debug"] else "CASTLING_OR_RULE_MISMATCH",
            best_debug=best,
            fen=state["fen"],
            raw=f.log.copy(),
            wall_ns=time.monotonic_ns() - start,
            scope="finite UCI 512 nodes at native FEN; repetition history not transported into Stockfish, no exact proof",
        )
    finally:
        f.close()


def c4(r):
    seq = "".join(str(a + 1) for a in r["history"])
    t = time.monotonic_ns()
    p = subprocess.run(
        [str(ext("c4solver")), "-a", "-b", str(ext("7x6_small.book"))],
        input=seq + "\n",
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=6,
    )
    tok = p.stdout.strip().split()
    assert p.returncode == 0 and len(tok) == 8 and tok[0] == seq, (
        p.returncode,
        p.stdout,
        p.stderr,
    )
    vals = list(map(int, tok[1:]))
    assert [i for i, v in enumerate(vals) if v != -1000] == r["legal"]
    return dict(
        engine="Pascal Pons Connect4",
        status="OK",
        values={str(i): int(vals[i] > 0) - int(vals[i] < 0) for i in r["legal"]},
        distance_scores=vals,
        raw=p.stdout,
        stderr=p.stderr,
        wall_ns=time.monotonic_ns() - t,
        scope="external exact gravity WDL",
    )


def main():
    rows, _ = load("test")
    out = []
    oracle = []
    rulechecks = 0
    games = {
        "hex5": pyspiel.load_game("hex(board_size=5,swap=False)"),
        "tictactoe": pyspiel.load_game("tic_tac_toe"),
        "gravity_connect4": pyspiel.load_game("connect_four"),
    }
    for r in rows:
        lane = r["lane"]
        ix = r["family"] - P["test_seeds"][0]
        if lane in games:
            s = replay(games[lane], r["history"])
            assert not s.is_terminal()
            assert list(s.legal_actions()) == r["legal"], (
                lane,
                r["family"],
                s.legal_actions(),
                r["legal"],
            )
            rulechecks += 1
            if lane == "tictactoe" or lane == "hex5" and len(s.legal_actions()) <= 6:
                vv = minimax(s)
                assert len(vv) == len(r["legal"])
                oracle.append(
                    dict(
                        lane=lane,
                        family=r["family"],
                        engine="OpenSpiel exhaustive minimax",
                        values={str(a): v for a, v in zip(r["legal"], vv)},
                    )
                )
        fn = None
        if lane == "gravity_connect4" and ix % 3 == 2:
            fn = c4
        elif ix in (0, 4, 8) and lane.startswith("chess"):
            fn = fish
        elif ix in (0, 4, 8) and lane.startswith("go") and lane.endswith("_cn"):
            fn = gnu
        elif ix in (0, 4, 8) and lane == "hex5":
            fn = mohex
        if fn:
            try:
                z = fn(r)
            except (
                AssertionError,
                ValueError,
                RuntimeError,
                OSError,
                subprocess.TimeoutExpired,
            ) as e:
                z = dict(engine=fn.__name__, status="FAILED", error=repr(e)[:2000])
            z.update(lane=lane, family=r["family"], history=r["history"])
            out.append(z)
            if z["status"] == "OK" and "values" in z:
                oracle.append(
                    dict(
                        lane=lane,
                        family=r["family"],
                        engine=z["engine"],
                        values=z["values"],
                    )
                )
            print(
                "EXTERNAL",
                lane,
                r["family"],
                z["status"],
                z.get("best", z.get("best_debug", None)),
                flush=True,
            )
    # actual independent rule checks at every complete bounded-game trajectory in these three games
    a, _ = load("arena")
    b, _ = load("arena_native")
    c, _ = load("arena_small")
    a += b + c
    games_checked = 0
    for g in a:
        if g["lane"] not in games:
            continue
        s = replay(games[g["lane"]], g["history"][: g["initial_plies"]])
        for i, m in enumerate(g["moves"]):
            q = m["receipt"]
            assert not s.is_terminal() and list(s.legal_actions()) == q["legal"]
            assert q["best"] == g["history"][g["initial_plies"] + i]
            s.apply_action(q["best"])
        assert s.is_terminal() == g["terminal"]
        if s.is_terminal():
            assert (
                int(s.returns()[0 if g["candidate_player"] == 1 else 1])
                == g["candidate_wdl"]
            )
        games_checked += 1
    for k, v in E["external"].items():
        assert sha(v["path"]) == v["sha256"]
    write(
        D / "EXTERNAL141.json",
        dict(
            references=out,
            oracles=oracle,
            rule_root_checks=rulechecks,
            rule_games_checked=games_checked,
            open_spiel_version=pyspiel.__version__,
            scope="external finite Stockfish/GNU Go/MoHex recommendations not exact; independent exact C4 and small TTT/Hex minimax; Rapfi actual NNUE used in data and search, not merely reference",
        ),
    )
    print(
        "EXTERNAL_SUMMARY",
        Counter((x["engine"], x["status"]) for x in out),
        "oracles",
        Counter(x["lane"] for x in oracle),
        "rules",
        rulechecks,
        games_checked,
        flush=True,
    )


if __name__ == "__main__":
    main()
