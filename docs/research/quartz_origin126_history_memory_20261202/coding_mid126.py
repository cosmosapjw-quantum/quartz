from checkpoint126 import *
import runner126 as r

assert "1 passed; 0 failed" in (RUN / "RUSTTEST126.log").read_text()
assert "native game smoke PASS" in (RUN / "SMOKE126.log").read_text()
for k, gs in read(RUN / "SMOKE126.json").items():
    a, b = k.split("__")
    for g in gs:
        r.verify(g, a, b)
    r.parity(*gs)
f = md(
    "C05.md",
    """Actual Python evaluator memory and validated Rust history request. Both old RED and actual new GREEN, focused Rust parser test, actual tiny torch model exact-key/copy/version/prune test, four complete native games with same-input/output and proof parity. All trace mode requests use original evaluator, no default change. C03 arithmetic count 208 was incorrect: frozen plan totals 64+144+32+8=248 direct games. No experimental design change.""",
)
commit(
    "C05",
    "Implement exact evaluator memory and validated native history",
    [
        f,
        D / "implement126.py",
        D / "runner126.py",
        D / "smoke126.py",
        D / "coding_mid126.py",
        ROOT / "quartz/memory126.py",
        ROOT / "quartz/torch_inference_runtime.py",
        ROOT / "src/mcts_server.rs",
        ROOT / "scripts/p2/p2bench.py",
    ],
)
s = r.run("dev")


def signal(v):
    return 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])


credit(
    "126:dev:" + sha(D / "SUMMARY_DEV_X1126.json"),
    {
        a: signal(s[a + "__" + b])
        for a, b in (("C", "W"), ("R", "H"), ("P", "R"), ("M", "H"))
    },
    8,
)
w = read(D / "MATHHARNESS126.json")
w["seq126_proposal"]["dev"] = s
write(D / "MATHHARNESS126.json", w)
f = md(
    "C06.md",
    """64 actual paired development games, independent per-game exact LRU/containment/output and root-history replay. Model freeze verified; physical rows and logical calls separated. Matched semantic aliases credited only by measured physical/CPU economics, not nominal wins. No fit or modifications after outcomes.""",
)
commit(
    "C06",
    "Measure development actual memory hit rates and cost",
    [f, D / "SUMMARY_DEV_X1126.json"],
)
print("DEV126", json.dumps(s), flush=True)
