from checkpoint125 import *
import experiment125 as ex, panel125 as p

assert len(read(RUN / "GREEN125.log")) == 6
assert "1 passed; 0 failed" in (RUN / "RUSTTEST125.log").read_text()
for r in read(RUN / "GREEN125.log"):
    b = [0] * 49
    for i, m in enumerate(r["opening"]["moves"]):
        b[m] = 1 if i % 2 == 0 else -1
    for a, z in r["arms"].items():
        p.features(z, b, 1, a)
    p.common(r)
f = md(
    "C05.md",
    """Actual resident prefix controller E/F and explicit risky H; old real RED, release GREEN30 requests, focused Rust exact ties/overlay test. Independent reference proof replay and each actual purchase/stop time replay, exact W proof paths, physical suffix NN rows. Math reference source included. No default change.""",
)
commit(
    "C05",
    "Implement stable-rank early proof and exact paid-prefix stop",
    [
        f,
        D / "math125.py",
        D / "implement125.py",
        D / "prefix125.rs",
        D / "panel125.py",
        D / "coding_mid125.py",
        ROOT / "src/mcts/prefix125.rs",
        ROOT / "src/mcts/mod.rs",
        ROOT / "src/mcts/reinvest114.rs",
        ROOT / "scripts/p2/p2bench.py",
    ],
)
s = p.run("causaldev", ex.NEW)
credit(
    "125:dev:" + s["source_sha"],
    {
        a: s["pairs"][a + "__" + b]["mean"]
        for a, b in (("E", "W"), ("F", "E"), ("H", "W"))
    },
    16,
)
w = read(D / "MATHHARNESS125.json")
w["seq125_proposal"]["dev"] = s
write(D / "MATHHARNESS125.json", w)
f = md(
    "C06.md",
    """16 actual development reached roots, five policies, actual W/W and W/X terminal continuation with own NN/proof costs. Baseline suffix parity. Exact E/F move, proof and physical suffix count parity. No fit or policy modification after outcomes. Credit paired utility difference, not nominal visits.""",
)
commit(
    "C06",
    "Measure development actual paid NN savings and adverse H",
    [f, D / "SUMMARY_CAUSALDEV125.json"],
)
print("DEV125", json.dumps(s), flush=True)
