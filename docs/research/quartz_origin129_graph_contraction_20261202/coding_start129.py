from checkpoint129 import *
import experiment129 as ex


def st(i, note, body, fs=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *fs])


assert git("log", "-1", "--format=%s").startswith("research(origin129 R10)")
ex.plan()
p = read(D / "PLAN129.json")
assert sum(x["n"] for x in p["panels"].values()) == 22
st(
    1,
    "Freeze exact paired implementation contrasts and costs",
    """4 dev,8 independent,4 transfer families (two Origin128 trained but weak models),6 timing. 24+64+16=104 direct games, same B64 logical budget. D/E board-deferred walk, T/D interval blocks, U/R retained stats, T/F combined evaluation reuse. All expected exact paths; use cost-only credit. Full default and B128 diagnostic. No new training/NI, prior P2 unchanged.""",
    [
        D / "PLAN129.json",
        D / "experiment129.py",
        *[Path(v["path"]) for v in p["panels"].values()],
    ],
)
st(
    2,
    "Map exact state quotient and local batch backup",
    """Graph selection shares same score helpers and root pruning; typed key successor with monotone occupancy, actual TT visit audit. Reconstruct only for NN. Repeat after actual same terminal path twice; bounded interval cert at every ancestor, no FPU, no score approximation; local arithmetic exact ordering with RTT. Whole live graph fingerprint includes TT slot identities, edge counts/weights/M2, RTT/priors and sharing layout. No default change.""",
)
st(
    3,
    "Specify independent verification and cost accounting",
    """Existing Origin128 independent full path, NN input/output, proof readout and LRU replay. Compare exact receipt excluding instrumentation fields, graph fingerprint and actual per-turn physical rows. Native focused tests of bitwise repeated backup and interval bound, timing loop separately from digest/proof. Fixed same-root requests, multiple reps, original binary default parity. Keep logical visits unchanged; no extra strength credit.""",
    [D / "red129.py"],
)
f = RUN / "RED129.log"
with f.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "red129.py"), "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing graph contraction129 receipt" in f.read_text(), (
    f.read_text()[-2000:]
)
st(
    4,
    "Observe actual old RED and isolate serial resource",
    """Actual Origin128 server ignores new contraction129, expected missing receipt. Dedicated release target, same existing SHM evaluator factory, CPU1, no native subagents. No new outcomes observed.""",
    [D / "coding_start129.py"],
)
