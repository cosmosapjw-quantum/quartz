from checkpoint113 import *
import experiment113 as ex

p = read(D / "PLAN113.json")
assert (
    len(
        {
            o["opening_id"]
            for x in p["panels"].values()
            for o in read(x["path"])["openings"]
        }
    )
    == 124
)
f = md(
    "C01.md",
    """Frozen E5 exact forcing-family baseline, S5/B5/T5 mutations, M5/F3 strong controls. Fresh 12 development, 20 arena, 80 teacher and 12 transfer families, disjoint opening identity from available P2/111/112. Native EXIT1, same evaluator/visit budget, actual CPU/NN. Four new scratch evaluators, two matched seeds per teacher policy, 4 epochs, no generality claim. No future selection by outcomes.""",
)
commit(
    "C01",
    "Freeze fresh native and multi-seed teacher panels",
    [f, D / "PLAN113.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
f = md(
    "C02.md",
    """Map class bitsets to src/mcts/proof111.rs; prepare_edge_slots local parent object before child apply, only B5/T5 and n_pending>=2, terminal bypass. Opponent class shifts after mover placement and color swap. S5 direct profile uses sparse triple window IDs; B5 shared class old delta; T5 both. TT receipt counters include parent scans, materialization work and sparse work. No persistent cache or root-policy mutation.""",
)
commit("C02", "Trace exact class and sparse incidence into native engine", [f])
f = md(
    "C03.md",
    """88 windows fit u128; parent ordered color class arrays 2x5. Static incidence[49], active categories enumerated in ascending window index. Old delta and sparse identical predicates, unknown remains unknown. Shared parent costs counted once; child full scans and active enumeration separate aggregate work proxy. Serial exact outputs; parallel exploratory. Teacher split by opening before D4 augmentation, matched sample budget and two seeds.""",
)
commit("C03", "Specify bitset, work-counter and training contracts", [f])
log = RUN / "RED113.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment113.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing proof113 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
f = md(
    "C04.md",
    """Old actual binary rejected new proof receipt contract (missing window work field). Preserve same test for GREEN. Isolated worktree and target dir, two game workers and four training threads, no unrelated process modification. Plan frozen before result.""",
)
commit(
    "C04",
    "Observe actual request-boundary RED before implementation",
    [f, D / "experiment113.py", D / "coding_start113.py"],
)
