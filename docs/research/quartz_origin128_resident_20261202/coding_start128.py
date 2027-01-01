from checkpoint128 import *
import experiment128 as ex


def st(i, note, body, fs=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *fs])


assert git("log", "-1", "--format=%s").startswith("research(origin128 R10)")
ex.plan()
p = read(D / "PLAN128.json")
assert sum(x["n"] for x in p["panels"].values()) == 22
st(
    1,
    "Freeze exact history and additional-budget game comparisons",
    """4 dev,10 independent,4 transfer families (two old frozen models),4 replay. 40+100+32=172 paired direct games, plus matched actual history replay. Common new B64 PUCT+W proof and root cert. F/E/C/R same new visit budget; L/A count credits. Distinct from P2 W16 and no NI. Existing cleaned worktree paths resolved from checked-out committed documents, original failure saved.""",
    [
        D / "PLAN128.json",
        D / "experiment128.py",
        *[Path(v["path"]) for v in p["panels"].values()],
    ],
)
st(
    2,
    "Map resident state and count credit to native graph",
    """New opt-in per-process single engine, exact request signature and history extension, no intermediate expansion. Drop on root cert/failed promotion. Fresh construction raw evaluator, per-request delta, new visits counted separately. Graph reset all TT slot-reachable nodes plus root, including evicted children, serial no VL. Proof postprocessing is W124, not persistent overlay; old terminal node certificates retained. No default path change.""",
)
st(
    3,
    "Specify verifiable native receipts and independent replay",
    """Record old root, history extension, matched edges, promoted root exact identity, inherited/pre/post arms, reset counts, per-visit root move and reward and logical NN delta; no stale best_move. Full evaluator tensor traces via Origin126, exact hit LRU replay. Matched F/E equality and C/R/L/A nonaliases. Dataset preparation from actual P2 teacher trajectories: same labels, D4 opening split and canonical crossfold exclusion before augmentation; CPU training separate if feasible.""",
    [D / "red128.py"],
)
f = RUN / "RED128.log"
with f.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "red128.py"), "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing resident128 receipt" in f.read_text(), (
    f.read_text()[-2000:]
)
st(
    4,
    "Observe actual old native RED and freeze resource scope",
    """Old real server lacks resident128 and ignores optional request. Actual failure at receipt. Single thread inference, dedicated target; GPU utility unavailable. No native subagents; no adequately trained independent checkpoint assumed.""",
    [D / "coding_start128.py"],
)
