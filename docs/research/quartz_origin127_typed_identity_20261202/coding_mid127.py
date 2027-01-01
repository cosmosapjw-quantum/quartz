from checkpoint127 import *
import runner127 as r, experiment127 as ex

assert "1 passed; 0 failed" in (RUN / "RUSTTEST127.log").read_text()
assert "native typed smoke PASS" in (RUN / "SMOKE127.log").read_text()
row = read(RUN / "SMOKE127.json")
h = row["opening"]["moves"]
for a, z in row["arms"].items():
    r.verify_tt(z, h, a)
files = [
    D / x
    for x in (
        "identity127.rs",
        "implement127.py",
        "runner127.py",
        "smoke127.py",
        "coding_mid127.py",
    )
]
files += [
    ROOT / x
    for x in (
        "src/game.rs",
        "src/games/gomoku.rs",
        "src/mcts/identity127.rs",
        "src/mcts/tt.rs",
        "src/mcts/expand.rs",
        "src/mcts/select.rs",
        "src/mcts/mod.rs",
        "src/mcts_server.rs",
    )
]
f = md(
    "C05.md",
    """Native optional typed identity interner, legacy physical-pointer audit and terminal quotient, full selected key list; actual old RED, release GREEN, actual eight policy smoke requests and focused Rust test of true TT pointer identity and undo, including exact terminal sharing. The final implementation refines the initial build to prefetch the actual typed key and export visited identities; separate final build logs. No default or QIPC cache change.""",
)
commit("C05", "Implement native typed TT and actual node identity audit", [f, *files])
s = r.run("dev")
sig = lambda v: (
    v["score"] - 0.5 + 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])
)
credit(
    "127:dev:" + sha(D / "SUMMARY_DEV_X1127.json"),
    {
        a: sig(s[a + "__" + b])
        for a, b in (("S", "W"), ("J", "H"), ("K", "J"), ("Q", "J"))
    },
    4,
)
w = read(D / "MATHHARNESS127.json")
w["seq127_proposal"]["dev"] = s
write(D / "MATHHARNESS127.json", w)
f = md(
    "C06.md",
    """32 actual paired development games; exact raw NN tensor key, full game legality, independent original proof path and logical/physical row accounting, typed node alias counters and witness checks. All candidates frozen; no tuning. Credit actual paired cost/score by distinct contrast, not historic evidence.""",
)
commit(
    "C06",
    "Measure development actual graph identity and history costs",
    [f, D / "SUMMARY_DEV_X1127.json"],
)
print("DEV127", json.dumps(s), flush=True)
