from external144 import *

prior = ROOT / "docs/research/quartz_origin143_single_trace_learning_20261203"
z = next(
    q
    for q in read(prior / "EXTERNAL143.json")["references"]
    if q["status"] == "CASTLING_OR_RULE_MISMATCH"
)
raw = (
    ROOT.parent
    / "quartz_origin143_single_trace_learning_run_20261203/test_chess960.jsonl"
)
r = next(q for q in map(json.loads, raw.open()) if q["family"] == z["family"])
assert (
    r["history"] == z["history"]
    and z["best_debug"] == "g1h1"
    and "g1g1" in r["legal_debug"]
)
p = subprocess.Popen(
    [str(BIN), "--server"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
    bufsize=1,
)
try:

    def request(q):
        p.stdin.write(json.dumps(q) + "\n")
        p.stdin.flush()
        a = json.loads(p.stdout.readline())
        assert a["status"] == "ok", a
        return a

    st = request(dict(cmd="chess_state", game="chess960", chess960_index=137))
    for a in r["history_debug"]:
        assert a in st["legal_moves"]
        st = request(
            dict(
                cmd="chess_apply",
                game="chess960",
                fen=st["fen"],
                move_uci=a,
                chess_history_hashes=st.get("history_hashes", []),
            )
        )
    assert st["fen"] == z["fen"] and set(st["legal_moves"]) == set(r["legal_debug"])
    nxt = request(
        dict(
            cmd="chess_apply",
            game="chess960",
            fen=st["fen"],
            move_uci="g1g1",
            chess_history_hashes=st.get("history_hashes", []),
        )
    )
finally:
    p.stdin.close()
    try:
        p.wait(timeout=2)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
f = UCI(ext("stockfish"))
try:
    f.send("uci")
    f.until(lambda s: s == "uciok")
    f.send("setoption name UCI_Chess960 value true")
    f.send("isready")
    f.until(lambda s: s == "readyok")
    f.send("position fen " + st["fen"] + " moves g1h1")
    f.send("d")
    f.send("isready")
    out = f.until(lambda s: s == "readyok")
    fen = next(x.split("Fen:", 1)[1].strip() for x in out if x.startswith("Fen:"))
finally:
    f.close()
assert nxt["fen"].split()[:2] == fen.split()[:2]
assert all(c.islower() or c == "-" for c in nxt["fen"].split()[2]) and all(
    c.islower() or c == "-" for c in fen.split()[2]
)
write(
    D / "CASTLE_RECHECK144.json",
    dict(
        prior_family=r["family"],
        prior_fen=st["fen"],
        native_move="g1g1",
        stockfish_uci960_move="g1h1",
        native_result=nxt["fen"],
        stockfish_result=fen,
        board_and_side_equal=True,
        scope="specific historical Chess960 mismatch reproduced by actual two engine transitions; same king/rook result, white castling rights cleared. Not global Chess960 rules audit.",
    ),
)
print("CASTLE_RECHECK", nxt["fen"], fen, flush=True)
