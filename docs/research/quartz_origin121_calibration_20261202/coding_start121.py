from checkpoint121 import *
import experiment121 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN121.json")
assert sum(x["n"] for x in p["panels"].values()) == 72
st(
    1,
    "Freeze new independent root and game panels",
    """24+24 new stratified unresolved roots,16 arena and8 transfer starts. Six arms X/T/A/K/C/H, same B5 and prefix. Two fixed opponents and two frozen prior scratch models. Historical fit frozen R07, no new tuning. Exact parity K/T and H/C, logical budget unchanged, physical count separate. Exploratory not NI.""",
    [D / "PLAN121.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map learned certificate model and leaf identity into native search",
    """Existing Frontier119::query consumes one deterministic E5 leaf, extend request-local shared cache for K/H only; preserve logical query, node creation and exact interval. C/H use immutable 72x5 table from MODEL121 with explicit feasibility mask; expected gain over exact signs, expected paid cost and STOP threshold. Existing flags remain unchanged.""",
)
st(
    3,
    "Specify calibration and memoization receipts",
    """K/T and H/C same actual root trace and result, physical query=logical-hit. Cache full ordered masks, no persistent global state or DAG propagation. C/H full8 only, probability vector/cost and exact score receipts. Python independent full scheduler and cache sequence replay, same root NN prefix, actual utility with logical and physical proof price sensitivity. No hard CPU cap or population inference.""",
)
log = RUN / "RED121.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment121.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing calibration121 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe actual native RED for new policies",
    """Old native binary with new mode flags lacks calibration121 contract. Real request RED confirmed; same smoke reused. Dedicated worktree and target, CPU venv and two workers. Native subagent unavailable.""",
    [D / "experiment121.py", D / "coding_start121.py"],
)
