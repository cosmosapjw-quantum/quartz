from checkpoint118 import *
import experiment118 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN118.json")
assert sum(x["n"] for x in p["panels"].values()) == 72
st(
    1,
    "Freeze new paired root, arena and scratch transfer panels",
    """24+24 depth-stratified unresolved roots, 16 independent arena and 8 transfer opening families; two actual fixed opponent tails. P/B unchanged; V/R/X same prefix, 64 per candidate query cap. Freeze model hashes, prices, panels before new data. Two frozen Origin113 scratch models for exploratory transfer; no new training or NI.""",
    [D / "PLAN118.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map exact directed kernel into existing proof and readout",
    """Reuse adaptive117 policy marker plus bit30 and distinct mode bits. Same root top2 unknown, existing B5 and B117 controls, add goal field and work counters. No TT or backup mutation, exact overlay only. Classify root branch once, update child class by incidence, materialize active E5 windows. Target predicate only. Unsupported game path unchanged.""",
)
st(
    3,
    "Specify precise cap, forced reduction and query-order contract",
    """At unknown node use full eligible leaf scan then recurse previously unknown children without repeated oracle query; singleton forced response if opponent immediate threat, otherwise all legal moves. Sort by own two-empty then three-empty incident windows; goal sign determines OR/AND. depth3, cap64. Exact target only. P/B/V/R/X identical NN/visit prefix. CPU not fixed; count proof queries, scans, actual ns and full request CPU. Fixed X structural mixed, no learned weights this cycle.""",
)
log = RUN / "RED118.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment118.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing polarity118 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe real native RED before modification",
    """Old binary fails new goal-aware receipt at actual native NN request. Preserve same test for GREEN. Isolated worktree and target, existing CPU venv, two workers; no native agents or external compute.""",
    [D / "experiment118.py", D / "coding_start118.py"],
)
