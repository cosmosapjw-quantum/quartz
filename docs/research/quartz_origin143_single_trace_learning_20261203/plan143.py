from checkpoint143 import *

p = dict(
    lanes=read(D / "ENGINES143.json")["lanes"],
    train_seeds=list(range(1431000, 1431064)),
    calibration_seeds=list(range(1432000, 1432024)),
    acceptance_seeds=list(range(1432500, 1432524)),
    test_seeds=list(range(1433000, 1433024)),
    arena_seeds=[1434000, 1434001],
    native_arena_seeds=[1435000, 1435001],
    rapfi_arena_seeds=list(range(1435000, 1435024)),
    optimizer_seeds=[1437, 1438],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "T", "S25", "O25", "OC", "OV", "O100"],
    eligible=["S25", "O25", "OC", "OV", "O100"],
    selector="both seeds >=1% reference loss gain vs B and nonnegative gain vs T; else B",
    risk_slots=[12, 32],
    risk_prices=[0.005, 0.01, 0.02, 0.04],
    fit=">=4 halts, positive actual predicted NN savings, max paired successor batch degradation <=.1, mean <=.02; max savings then lowest price",
    acceptance="fresh24: >=4 actual halts, positive calls saved, zero max paired batch degradation >.1, mean <=.02; zero-event CP upper .117346 conditional iid, unconditional root-event risk only, threshold .15; not conditional among stopped. No refit.",
    allocation="native choose (arm,m) from m=1/2/4/8 at12 maximizing conditional Beta KG/m, actual forced block, then ordinary64. C ordinary exact call match target A, cap512; unmatched excluded",
    teacher="B/S/O same native cap64 and exact empirical trace; S one final bounded scan, O online depth<=3 event facts no tree scan or index; T ordinary until O measured wall + audit wall, cap512, actual residual reported, not exact equal CPU",
    scope="23 native configs all; actual Rapfi 24 paired openings, native reference 64/256 finite, 40 exact roots, external refs, X1 fixture; no new A1 arena in this bounded round; all23 small models and actual B/Q plus diagnostic games. No production promotion.",
)
write(D / "PLAN143.json", p)
commit(
    "C01",
    "Freeze single-trace, price-calibrated risk and adaptive block contracts",
    [
        D / "PLAN143.json",
        D / "plan143.py",
        md("C01.md", p["scope"] + "\n" + p["teacher"]),
    ],
)
commit(
    "C02",
    "Map exact path-local facts to actual MCTS expansion events",
    [
        md(
            "C02.md",
            "Separate observer from native N/W, rule terminal replay and exact ancestor closure only on selected path. S final scan on same tree. No index or extra evaluator. A native forced block uses actual counts; C exact call match. V risk from actual prefix stats and unseen upper1, not certified posterior.",
        )
    ],
)
commit(
    "C03",
    "Freeze training and decision acceptance procedure",
    [
        md(
            "C03.md",
            "Fit thresholds on calibration, seal before acceptance; separate actual acceptance before holdout. Train B/T/S/O policy/value candidates with same states and Adam updates; strict tie-preserving redistribution. T real wall-target continuation and separate actual CPU/debit. No claim wall exact match. Pair reverse-order B/S/O timing. External finite vs exact oracle kept distinct.",
        )
    ],
)
