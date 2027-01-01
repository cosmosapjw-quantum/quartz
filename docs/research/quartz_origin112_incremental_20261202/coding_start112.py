from checkpoint112 import *
import experiment112 as ex

p = read(D / "PLAN112.json")
assert (
    len(
        {
            o["opening_id"]
            for x in p["panels"].values()
            for o in read(x["path"])["openings"]
        }
    )
    == 64
)
f = md(
    "C01_BASELINE.md",
    """Frozen 12 development, 20 prospective, 24 training and 8 transfer opening families, disjoint D4 canonical starts from prior P2 and Origin111. Main EXIT1 native experiment F5/M5/F3 matched controls. D5/F5 serial exact, R5/E5 serial exact; compare direct game economics without conflating score. Separate small teacher-distribution training pilot, two new scratch models trained on matched A1 vs C3L teacher games, not competent evaluator claim. Same training seed, architecture, epochs and number of openings; unequal trajectory lengths reported. No N1 confirmatory claim.""",
)
commit(
    "C01",
    "Freeze new disjoint panels and matched native controls",
    [f, D / "PLAN112.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
f = md(
    "C02_MAP.md",
    """Existing src/mcts/proof111.rs profile builds own pairs/triples, no opponent graph; delta modes add opponent adjacency only when needed. prepare_edge_slots asks proof before TT; per-search optional cache with complete masks separate from TT. MctsEngine::new sets mode; meta JSON emits actual state queries vs scans, deltas, pressure rejects and cache hits/misses. Existing unchanged proof modes and P2 flags preserved. p2bench actual NN physical rows with disabled Python cache.""",
)
commit("C02", "Map exact delta and reuse to existing engine and telemetry", [f])
f = md(
    "C03_DESIGN.md",
    """D5 fixed cap4 and exact old order, E5 uncapped lexical, R5 memoizes E5 value incl deterministic unknown. Complete key and shard lock, 4096 slots allocated lazily only R5, collision overwrites without semantic error. Compute outside lock; cache reports hit/miss separately. Proof mode flags512/1024/2048. Training pilot uses fixed EXIT1 teacher for both target policies, fresh scratch seeds and grouped-by-opening holdout before augmentation, no selection by evaluation results.""",
)
commit(
    "C03", "Design bounded exact-key cache, delta work units and training control", [f]
)
log = RUN / "RED112.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment112.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing proof112 receipt" in log.read_text(), (
    log.read_text()[-2000:]
)
f = md(
    "C04_RED.md",
    """Actual original binary through Python-Rust NN request lacks delta/cache telemetry, same smoke to rerun after edit. Two game workers, bounded native build jobs, isolated target, no other processes modified. Training pilot bounded to two small models and two epochs; validation by whole opening family. Preserve data, no independent generality assertion.""",
)
commit(
    "C04",
    "Observe actual native RED before changing engine",
    [f, D / "experiment112.py", D / "coding_start112.py"],
)
