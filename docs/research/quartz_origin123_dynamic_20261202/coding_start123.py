from checkpoint123 import *
import experiment123 as ex, behavior123 as beh


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


ex.plan()
p = read(D / "PLAN123.json")
assert sum(x["n"] for x in p["panels"].values()) == 96
st(
    1,
    "Freeze fresh actual baseline-game starts and panel contract",
    """48/24 T/X baseline families,16/8 arena/transfer starts, actual one reached black-to-move state per baseline family; 24+24 training split fixed before labels. Same EXIT1 and prior transfer models, actual cost-inclusive T tail versus T/X. No fresh NN training or NI.""",
    [
        D / "PLAN123.json",
        D / "experiment123.py",
        *[Path(x["path"]) for x in p["panels"].values()],
    ],
)
st(
    2,
    "Map stateful two-step macro to native frontier",
    """New modes U,J,P,Q,B,H, opt-in bit31+28. First R or V, second feasible STOP/resume/switch using first retained frontier and obligation state. First macro B/H may choose S,P,Q,T. Old modes unchanged. Native receipt of choice, bin, second action and mask; no hidden labels.""",
)
st(
    3,
    "Specify replay and on-policy baseline advantage sampling",
    """Actual baseline T/X games from old binary, select by baseline decision receipts (one per family, not outcome); compare T action against same subsequent T/X trajectory and two fixed opponents T/X. All own future proof and NN costs accounted. Stage-two fitted on first24 families, first stage on remaining24; freeze final model before independent alternative labels. Exact independent proof replay and common prefix parity.""",
    [D / "behavior123.py"],
)
log = RUN / "RED123.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment123.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing dynamic123 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
for s in ("behavdev", "behavtest"):
    beh.gen(s)
res = beh.extract()
print("REACHED123", json.dumps(res), flush=True)
st(
    4,
    "Collect actual baseline trajectories and observe old native RED",
    """Old real binary fails new native receipt. Actual 144 paired-color baseline games (T vs X), selected reachable states fixed before alternate actions. No parallel agent, worker cap2, dedicated Rust build. Both panels frozen; test alternative outcomes not collected.""",
    [
        D / "REACH123.json",
        *[Path(x["path"]) for x in res.values()],
        D / "coding_start123.py",
    ],
)
