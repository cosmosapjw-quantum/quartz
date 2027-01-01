from checkpoint119 import *
import experiment119 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN119.json")
assert sum(x["n"] for x in p["panels"].values()) == 72
st(
    1,
    "Freeze same-prefix proof frontier panel and transfer",
    """24+24 fresh stratified unresolved roots; 16 arena and 8 transfer opening families. P/X unchanged, G/D/J same B5 and exact readout; query upper cap128 and fixed tail price. Two previously trained scratch evaluators, no new training. Freeze input hashes and all contrasts before outcomes, exploratory only.""",
    [D / "PLAN119.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map retained exact interval tree to existing native controller",
    """Reuse incremental Classes, goal_leaf118, exact root decision overlay; frontier stores queried path nodes and unqueried eligible ordering. Advance one actual query; refresh negamax intervals up ancestor path. Goal masks use valid interval exclusion. G/D same depth/order and cap. J shared cap with 16-query slices, actual incumbent-first, goal fallback, no reset.""",
)
st(
    3,
    "Specify actual resume and cost contracts",
    """Each branch records per-slice goal, budget, before, paid and root-perspective bound after. For fixed goal, partition execution identical to one-shot. J switches to sign-agnostic when target cannot progress, alternates available branches, reuses intervals; stops on exact win or exhausted cap. Exact only reaches root readout. One query per new path node; distinct transposition paths not merged. No hard CPU or matched realized cost claim. Strong X comparison and new matched G/D.""",
)
log = RUN / "RED119.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment119.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing frontier119 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe real native RED before implementation",
    """Old binary with new combination flags lacks frontier119 kind/receipt, observed actual failure. Same smoke reused. Isolated worktree, dedicated target, existing CPU venv and two workers. No unrelated resource mutation.""",
    [D / "experiment119.py", D / "coding_start119.py"],
)
