from checkpoint120 import *
import experiment120 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN120.json")
assert sum(x["n"] for x in p["panels"].values()) == 72
old = read(D / "THEORY_CHECK120.json")
new = read(D / "THEORY_CORRECTED120.json")
assert all(
    old["counts"][k] == v
    for k, v in new["counts"].items()
    if k != "different_goal_traces"
)
st(
    1,
    "Freeze fresh comparison panels and correct small-game trace diagnostic",
    """24+24 unresolved depth-stratified roots,16 arena and8 transfer starts. Six policies X/G/J/N/T/A, same B5 and exact readout, same16 prefix and proof upper budget128. Two actual tail opponents and two frozen prior scratch models. No fitting or NI claim. Corrected diagnostic: original R07 trace list was a mutable reference subsequently extended by goal switch; snapshot copy before switch now measures fixed-goal trace difference. All soundness and other counts unchanged, original R07 preserved. No proof algorithm change.""",
    [
        D / "PLAN120.json",
        *[Path(x["path"]) for x in p["panels"].values()],
        D / "math120.py",
        D / "THEORY_CORRECTED120.json",
    ],
)
st(
    2,
    "Map work recurrence to resident interval frontier",
    """Extend Frontier119, reuse existing exact E5 and incremental classes. Reverse path-index pair recurrence, no cross-path sharing. Choose min child negative work for OR, max required positive work for AND, same tactical ties. N chooses cheaper sign each step, T fixed mixed; A choose expected decision gain proxy/work with exact current recommendation and shared budget. Keep exact bounds separate.""",
)
st(
    3,
    "Specify actionable receipts and fair comparisons",
    """Goal-specific work before/after slices, physical query paths in creation order, actual selected goal and score; A may choose only challenger or STOP, no unavailable action consumed. Max64 per branch N/T, common128 A, 8-query A slices and price1/4096. Match same backend, prefix, root readout, two opponents and actual CPU. No new fit or claims on actual calibrated probability.""",
)
log = RUN / "RED120.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment120.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing obligation120 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe old actual native RED before implementation",
    """Old binary lacks new proof obligation policy receipt at actual NN request; same native smoke reused. Dedicated worktree and target, existing CPU venv, two workers max. No native agents or GPU; no unrelated resource mutation.""",
    [D / "experiment120.py", D / "coding_start120.py"],
)
