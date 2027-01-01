from checkpoint124 import *
import experiment124 as ex, behavior124 as beh


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


ex.plan()
p = read(D / "PLAN124.json")
assert sum(x["n"] for x in p["panels"].values()) == 72
st(
    1,
    "Freeze baseline families and semantic-preservation contract",
    """24+24 actual T/X reached states from48 fresh opening families;16 direct paired arena and8 transfer families. Fixed EXIT1 and two existing scratch models. W full exact path identity, K same terminal exact branch results, I same readout and NN prefix; no new fit or default promotion. Price used only as descriptive proof saving. Logical and CPU cost separated.""",
    [
        D / "PLAN124.json",
        D / "experiment124.py",
        *[Path(x["path"]) for x in p["panels"].values()],
    ],
)
st(
    2,
    "Map bound and ancestor dependency to existing native controller",
    """New modes32-34 opt-in bit31+30. Same T sorted candidates and per-branch64; 16+48 slices, exact E5 and readout unchanged. Fixed array65 work pairs; recompute leaf and ancestors along directed path, no full table each query. K/I guard at second slice, all possible exact outputs. For I if redundant and +1 possible with suffix, all omitted readouts equal that win index (including absent suffix), so can stop suffix as well, preventing extra work due to skipping early win. If no such condition, preserve suffix. This is a direct corollary of R5; no heuristic cutoff. Record checks and actual reason.""",
)
st(
    3,
    "Specify independent actual path and cost verification",
    """Native W full trace equality to T, K outcome equality and prefix of T path, I final action and NN equality even if branch receipt differs. Replay Python finite readout outcome sets, suffix corollary, all exact and draw cases. Baseline game replay supplies fresh reached states; no future labels used for choices. Frozen matched openings and model. Exact cost may not dominate wall time; measure whole controller timing.""",
    [D / "behavior124.py"],
)
log = RUN / "RED124.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment124.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
# Previous decoder may panic on an unrecognized flag; the old binary cannot
# produce a new kind32 receipt. Check actual old request and specific audit.
assert r.returncode != 0 and "missing preservation124 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
for s in ("behavdev", "behavtest"):
    beh.gen(s)
res = beh.extract()
print("REACHED124", json.dumps(res), flush=True)
st(
    4,
    "Observe old RED and generate fresh reached-state baseline",
    """96 actual paired baseline games T/X and48 independent selected roots; decision receipt selection, one per family, outcome not used. Old native receipt fails. Worker cap2, dedicated Rust target, no agents. Test roots frozen before new policies run.""",
    [
        D / "REACH124.json",
        *[Path(x["path"]) for x in res.values()],
        D / "coding_start124.py",
    ],
)
