from checkpoint129 import *
import runner129 as r
import collections as C

assert "3 passed; 0 failed" in (RUN / "RUSTTEST_FINAL129.log").read_text()
assert "SMOKE129 PASS" in (RUN / "SMOKE129.log").read_text()
for k, gs in read(RUN / "SMOKE129.json").items():
    a, b = k.split("__")
    for g in gs:
        r.verify_game(g, a, b)
    r.pair(*gs, a, b)
for row in read(RUN / "WITNESS_RUN129.json"):
    h = row["root"]["h"]
    for z in row["arms"].values():
        r.verify(z, h, C.OrderedDict(), None)
    r.equal(row["arms"]["E"], row["arms"]["D"])
    r.equal(row["arms"]["D"], row["arms"]["T"])
f = md(
    "C05.md",
    """Actual strict graph walk without state reconstruction until paid leaf, exact interval-certified terminal block and local bitwise recurrence, logical TT repeat audit, whole live graph fingerprint. Actual old RED/new GREEN, release builds and three focused Rust tests. Removed unnecessary baseline path cloning before final tests. Six complete actual smoke games and four historically selected stress roots, actual 79 contracted visits with exact logical path/graph fingerprint and output parity. Stress is not independent performance. No default promotion.""",
)
commit(
    "C05",
    "Implement exact graph walk and certified terminal blocks",
    [
        f,
        D / "implement129.py",
        D / "runner129.py",
        D / "smoke129.py",
        D / "WITNESS129.json",
        D / "coding_mid129.py",
        ROOT / "src/mcts/contract129.rs",
        ROOT / "src/mcts/resident128.rs",
        ROOT / "src/mcts/select.rs",
        ROOT / "src/mcts/tt.rs",
        ROOT / "src/mcts/identity127.rs",
        ROOT / "src/mcts/mod.rs",
        ROOT / "src/mcts_server.rs",
    ],
)
s = r.run("dev")


def sig(v):
    return 0.05 * (1 - v["physical_ratio"]) + 0.05 * (1 - v["cpu_ratio"])


credit(
    "129:dev:" + sha(D / "SUMMARY_DEV_X1129.json"),
    {a: sig(s[a + "__" + b]) for a, b in (("D", "E"), ("T", "D"), ("U", "R"))},
    4,
)
w = read(D / "MATHHARNESS129.json")
w["seq129_proposal"]["dev"] = s
write(D / "MATHHARNESS129.json", w)
f = md(
    "C06.md",
    """24 actual paired development games, all six candidate sides as specified in PLAN129. Independently reconstruct each logical path, exact key, actual NN input/output sequence, root arm updates, proof readout, physical row and LRU counts; compare full graph fingerprint and entire semantic receipt on all mirrored turns. All modes frozen; cost-only distinct evidence. No strength credit for exact aliases.""",
)
commit(
    "C06",
    "Measure actual development graph contraction and cost parity",
    [f, D / "SUMMARY_DEV_X1129.json"],
)
print("DEV129", json.dumps(s), flush=True)
