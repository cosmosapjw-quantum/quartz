from checkpoint122 import *
import experiment122 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN122.json")
assert sum(x["n"] for x in p["panels"].values()) == 96
st(
    1,
    "Freeze complete intervention panel and independent validation",
    """48 training roots,24 independent roots,16 arena,8 transfer starts. Eight fixed macros S/L/R/V/F/D/X/T, E/G selected on training only. Same B5 16 common prefix; L up to32 visits. Actual two tails, same evaluator, no proxy outcomes. Predeclared EWM class120 and Gibbs tau.05, price1/128 and1/4096; no new evaluator training or NI.""",
    [D / "PLAN122.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map treatment versions to resident engine",
    """Opt-in high bit31 and subcode16-23. S stops at16, L continues to32 existing resident loop. R/V one8-query exact proof; F reuses same R frontier, D investigates original rival after R. X/T use exact prior routines. E/G choose actual macro before search; learned table keyed only by pre-treatment occupancy and visit gap. No runtime access to outcome panel.""",
)
st(
    3,
    "Specify full-information evaluation and paid transition receipts",
    """Verify prefix ordered backups and snapshot equal, not physical cloning. F/D common R8 slice equals R (path prefix, work, bounds), F resumes retained tree, D selects separate rival only if available. Invalid target STOP within treatment definition. Independent Python path replay and terminal legality, costs. Training panel actual all outcomes, full information empirical welfare; random masking IPW/AIPW diagnostic only.""",
)
log = RUN / "RED122.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment122.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing intervention122 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe old native RED for intervention macros",
    """Old actual binary does not implement new mode receipt, observed real NN request failure. CPU environment, dedicated worktree, two workers max; no native agents. New fixed panel binary first; freeze learned binary before test.""",
    [D / "experiment122.py", D / "coding_start122.py"],
)
