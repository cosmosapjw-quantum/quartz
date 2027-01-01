from checkpoint127 import *
import experiment127 as ex


def st(i, note, body, fs=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *fs])


assert git("log", "-1", "--format=%s").startswith("research(origin127 R10)")
ex.plan()
p = read(D / "PLAN127.json")
assert sum(x["n"] for x in p["panels"].values()) == 26
st(
    1,
    "Freeze factorial state-identity comparisons",
    """Fresh 4 dev,10 independent arena,6 transfer,6 high-budget roots. All W/H/S/J/K/Q use same W16 and evaluator; G/V FIX@128 diagnostic. W/H old board graph audited, S/J strict, K terminal quotient, Q canonical root. 32+120+48=200 direct games; separate12 high-budget requests. No new evaluator training, no fit or NI.""",
    [
        D / "PLAN127.json",
        D / "experiment127.py",
        *[Path(x["path"]) for x in p["panels"].values()],
    ],
)
st(
    2,
    "Map exact state key to TT construction and selected paths",
    """GameState optional identity127, Gomoku mode carried by clones and undo. Request-local exact interner of 3 words -> injective mixed ordinal; board old hash retained in audit. Bind resolved arena pointer to original identity, classify mismatches on actual materialization and selection. Exact leaf quotient distinct tag and sign. Expose per-search stats in response including A1 meta absent case. No global fingerprint cache, no shared-model or history repair for other games.""",
)
st(
    3,
    "Specify actual input/graph verification",
    """Validate mode and root history, full tensor trace-only Origin126, independent Python recompute identity from planes, root/candidate and proof path checks. Native 4-ply witness uses actual TT same pointer old vs distinct exact, terminal quotient share only equal game/value. Compare actual aliases and selected expanded unresolved node mismatches, record costs and score. No claim strict graph equals board graph. Q canonical occupied order only at root, last_move cleared; J/Q compare actual parity. Full subtree re-root deferred.""",
    [D / "red127.py"],
)
f = RUN / "RED127.log"
with f.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "red127.py"), "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing typed TT127 receipt" in f.read_text(), (
    f.read_text()[-2000:]
)
st(
    4,
    "Observe missing native identity receipt and isolate build",
    """Old actual FIX128 search ignores tt127, RED expected missing receipt. CPU1 per evaluator, dedicated target, no native subagents. Frozen source and independent opening families. No outcomes used for model fitting.""",
    [D / "coding_start127.py"],
)
