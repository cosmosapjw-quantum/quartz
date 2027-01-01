from checkpoint117 import *
import tail117 as tail

assert git("log", "-1", "--format=%s").startswith("research(origin117 C05)")
s = tail.run("causaldev")
g = tail.fit()
w = read(D / "MATHHARNESS117.json")
w["seq117_proposal"]["development"] = s
write(D / "MATHHARNESS117.json", w)
credit(
    "117:dev:" + s["source_sha"],
    {
        "C": s["pairs"]["C__P"]["mean"],
        "F": s["pairs"]["F__C"]["mean"],
        "B": s["pairs"]["B__P"]["mean"],
    },
    24,
)
f = md(
    "C06.md",
    """Initial dev tail replay failed: consecutive same-player receipts. Direct source repr and reproduction confirmed tail assigned pl=-1 at every iteration. Invalid raw JSONL/manifest/log retained with hashes in RUN, excluded from all fit and claims. Surgical change computes mover from move index and checks stone counts before every tail call; synthetic reference passes. Actual repaired 24 dev roots, four native policies, two fixed opponent tails, exact proof results and queries independently recomputed. Fit per-action ridge only on feasible states, average opponent utilities per root, freeze coefficients before independent test. Root proof cost separate, no tuning on test.""",
)
commit(
    "C06",
    "Repair tail alternation, execute valid development and freeze model",
    [
        f,
        D / "tail117.py",
        D / "repair117.py",
        D / "SUMMARY_CAUSALDEV117.json",
        D / "GATELOCK117.json",
        ROOT / "src/mcts/adaptive117_weights.rs",
    ],
)
print("DEV117", json.dumps(s), flush=True)
print("GATE117", json.dumps(g), flush=True)
