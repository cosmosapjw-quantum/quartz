from checkpoint117 import *
import experiment117 as ex


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


p = read(D / "PLAN117.json")
assert sum(x["n"] for x in p["panels"].values()) == 60
st(
    1,
    "Freeze stratified roots, two tail opponents and native arena",
    """24 dev +24 test exact-unresolved roots, six depths with four each, 12 separate arena starts. Fixed EXIT1, B5, P/C/F/B/A, actual two opponent tails B5V and A1V NN16 with own B5V. Price1/128 NN and 1/4096 proof queries, separate CPU. Ridge and action mask fixed. No NI or matched realized CPU claim.""",
    [D / "PLAN117.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map root local proof to actual resident tree",
    """At t16 existing adaptive116 snapshot provides seven features and focus. New 117 mask and proof candidates from visible unknown arms; up to two branch proofs, exact overlay applied only final readout. No TT or backup mutation, no new NN. Proof uses native E5 sparse and terminal check. Original 116 weights/flags unchanged.""",
)
st(
    3,
    "Specify exact cost and action contracts",
    """Proof queries <=64 per branch <=128 per request, depth2 bounded, full reply scan before recursive unknown expansion; counters for terminal scans, E5 window/triple/delta work and elapsed ns. F aliases C if no focus, A explicitly masks unavailable. Separate fixed controls and trained weights. Two opponents per root averaged, no independent double count. New flags marker bit29, F/B/A bits27/25/28.""",
)
log = RUN / "RED117.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment117.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing proof117 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe actual native RED before code",
    """Existing binary lacks new receipt at real NN request, verified expected RED. Isolated worktree, existing CPU venv, two workers, no other jobs modified. Native subagent unavailable. Preserve actual same smoke for GREEN.""",
    [D / "experiment117.py", D / "coding_start117.py"],
)
