from checkpoint141 import *

e = read(D / "ENGINES141.json")
p = dict(
    lanes=e["lanes"],
    train_seeds=list(range(1411000, 1411096)),
    calibration_seeds=list(range(1412000, 1412024)),
    test_seeds=list(range(1413000, 1413024)),
    arena_seeds=[1414000, 1414001],
    native_arena_seeds=list(range(1415000, 1415002)),
    rapfi_arena_seeds=list(range(1415000, 1415012)),
    small_arena_seeds=[1416000, 1416001],
    optimizer_seeds=[1417, 1418],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "A25", "A50", "A100", "W0", "W50", "D", "DP", "DV"],
    eligible=["A25", "A50", "A100", "D", "DP", "DV"],
    selector="both seeds >=1% proxy loss gain, else B; W0/W50 separate",
    stop_slots=[12, 32],
    stop_shares=[0.35, 0.5, 0.65, 0.8],
    min_stops=4,
    stop_selection="For each lane and evaluator identity independently: each stopped root max two-batch paired degradation <=.1, mean paired degradation <=.02 across all roots, >=4 stops and positive saved evaluator calls; maximize saved calls, then conservative threshold. Freeze before new test. Reference is contender child B64, two fresh streams; finite proxy not minimax.",
    allocation="A: 12..15 actual forced root iteration maximizing positive Beta(1,1) pseudo knowledge gradient, else PUCT, all remaining ordinary, same cap64.",
    event="N: per-engine shallow alias registry <=depth2, sticky terminal observation, full materialization no PW; observe only actual expansions, compare E at128 with reversed repeated order",
    scope="23 lanes, same old model B140 seed1407 separate calibration; all 23 native and small evaluator probes and paired games; 12 Rapfi native pairs. New 9-arm training, two seeds, same optimizer state/steps. Generation cost accounted, not equalized. Capped censoring; no A1 P2 or production promotion.",
)
write(D / "PLAN141.json", p)
commit(
    "C01",
    "Freeze contender-value reference, evaluator-specific gates and training splits",
    [
        D / "PLAN141.json",
        D / "plan141.py",
        md("C01.md", p["scope"] + "\n" + p["stop_selection"]),
    ],
)
commit(
    "C02",
    "Map existing native selection to actual root allocation and event registry",
    [
        md(
            "C02.md",
            "Use native select_in_place_filtered with optional forced root index, genuine expand/backprop, preserve N/W. Root full materialization, no PW. Track shallow minimum depth by arena identity, update on actual leaf expansion; exact proof remains full-history. Reuse 139 encoders/NN binary and 140 proof logic. Reference child searches separate evaluator streams.",
        )
    ],
)
commit(
    "C03",
    "Freeze numeric comparison, costs and causal training contrasts",
    [
        md(
            "C03.md",
            "Two child B64 batches per predeclared contender action, sign-flipped empirical child value; terminal direct. B256 target independent search seed and rollout seed. E/N at128 and B/V64 reversed timing repeats. D adaptive TV <=.125 alpha<=.5 with certified positive worst-case gain; DP/DV isolate heads; W0/W50 same weighted loss. Both seeds and no holdout selection. Actual generation cost recorded, no equal-generation budget claim.",
        )
    ],
)
