from checkpoint125 import *
import experiment125 as ex, behavior125 as beh


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


assert git("log", "-1", "--format=%s").startswith("research(origin125 R10)")
ex.plan()
p = read(D / "PLAN125.json")
assert sum(x["n"] for x in p["panels"].values()) == 50
st(
    1,
    "Freeze fresh reached-state and actual paid NN comparison",
    """16+16 baseline W/X opening families,12 arena and6 transfer. E/F exact W move and same proof traces, H noncertified8; same root cert and evaluator. No tuning or NI. Compare physical rows per move, full CPU and proof queries, not visits alone.""",
    [
        D / "PLAN125.json",
        D / "experiment125.py",
        *[Path(x["path"]) for x in p["panels"].values()],
    ],
)
st(
    2,
    "Map immutable exact arms and stable rank to resident MCTS",
    """Fresh serial run_reinvest114, materialized and visible all legal edges; no raw or forced mode. New receipt prefix125 with each proof purchase time and stable rank. Early proof result does not affect resident search, cached local Branch only. Same W proof kernel, exact ordinal/goal, finish at16 if no certificate.""",
)
st(
    3,
    "Specify independent prefix, proof and paid-row verification",
    """Compare actual prefix steps, count suffix NN from actual W, replay exact rank bound and proof trace. Full deterministic mirrored game path E/W and F/E; H/W adverse control and F/X nonalias. At no early certificate fallback W. Actual W/X baseline reached states and fixed W continuation against W/X. No cross-root cache.""",
    [D / "behavior125.py"],
)
log = RUN / "RED125.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment125.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing paid-prefix125 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
for s in ("behavdev", "behavtest"):
    beh.gen(s)
res = beh.extract()
print("REACHED125", json.dumps(res), flush=True)
st(
    4,
    "Observe native RED and collect actual reached baseline",
    """Old real binary lacks modes35..37 policy receipt semantics. Actual64 baseline W/X paired games, one selected root per family fixed before alternatives. Two workers, dedicated release target. No native agents. No test outcomes inspected.""",
    [
        D / "REACH125.json",
        *[Path(x["path"]) for x in res.values()],
        D / "coding_start125.py",
    ],
)
