from checkpoint128 import *
import runner128 as r

assert "1 passed; 0 failed" in (RUN / "RUSTTEST128.log").read_text()
assert "SMOKE128 PASS" in (RUN / "SMOKE128.log").read_text()
for k, gs in read(RUN / "SMOKE128.json").items():
    a, b = k.split("__")
    for g in gs:
        r.verify_game(g, a, b)
    r.pair(*gs, a, b)
f = md(
    "C05.md",
    """Actual full-history typed resident engine and fixed new visit controller, fresh raw evaluator fallback, graph-wide cold-stat reset, full path/leaf keys, exact proof overlay. Old native RED; first native release stalled because direct stdio evaluator incompatible with SHM ring client. Corrected to existing make_eval factory with actual broker/stdio route, preserved stall evidence. Actual repaired GREEN and Rust budget test, six full native smoke games independently audited. No production default change.""",
)
commit(
    "C05",
    "Implement resident typed graph and explicit per-turn budget credit",
    [
        f,
        D / "implement128.py",
        D / "runner128.py",
        D / "smoke128.py",
        D / "coding_mid128.py",
        ROOT / "src/mcts/resident128.rs",
        ROOT / "src/mcts/mod.rs",
        ROOT / "src/mcts/tt.rs",
        ROOT / "src/mcts_server.rs",
    ],
)
s = r.run("dev")
sig = lambda v: (
    v["score"] - 0.5 + 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])
)
credit(
    "128:dev:" + sha(D / "SUMMARY_DEV_X1128.json"),
    {
        a: sig(s[a + "__" + b])
        for a, b in (("E", "F"), ("C", "F"), ("R", "C"), ("L", "R"), ("A", "R"))
    },
    4,
)
w = read(D / "MATHHARNESS128.json")
w["seq128_proposal"]["dev"] = s
write(D / "MATHHARNESS128.json", w)
f = md(
    "C06.md",
    """40 actual paired development games with full path and evaluator tensor checks, independent W124 proof replay and exact readout, true per-turn logical/physical counts. F/E exact alias only; C/R/L/A distinct. No tuning after data. Credit only new paired cost and score, not inherited visit count as saved physical NN.""",
)
commit(
    "C06",
    "Measure development resident promotion, actual cost and strength",
    [f, D / "SUMMARY_DEV_X1128.json"],
)
print("DEV128", json.dumps(s), flush=True)
