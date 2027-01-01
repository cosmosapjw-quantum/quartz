from checkpoint139 import *

e = read(D / "ENGINES139.json")
p = dict(
    lanes=e["lanes"],
    search_arms=["B", "S", "F", "M", "J"],
    parity=[["S", "F"], ["M", "J"]],
    calibration_seeds=list(range(139100, 139106)),
    holdout_seeds=list(range(139200, 139208)),
    train_seeds=list(range(1391000, 1391032)),
    test_seeds=list(range(1392000, 1392012)),
    arena_seeds=[1393000, 1393001],
    optimizer_seeds=[1397, 1398],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    teacher="B empirical visit distribution (zero visit onehot native choice); Q correct B targets using exact J bounds, no synthetic visits; exact root value only if determined, else same B value",
    reference="B128 independent search proxy for heldout, exact TTT/C4 where available, external engine finite proxies separate",
    selection="calibration measured wall+Rust thread CPU geometric mean ratios within lane; require shared-bound regret no worse and ratio <.98 to choose F/J; else B. Freeze before holdout. Search objective price uses calibration median wall per baseline evaluator call and per-root wall ratio, not posthoc.",
    scope="small CPU supervised distillation, matched state distribution and SGD/Adam schedule; no full selfplay policy iteration or P2. 23 lanes, prior 21 + historical Go5 and Hex5. Color swap B/Q trained neural evaluators at identical visit cap and bounded move caps, censor nonterminal. Reproduce X1 previous results separately.",
)
write(D / "PLAN139.json", p)
commit(
    "C01",
    "Lock baseline, cost selection and prospective learning split",
    [
        D / "PLAN139.json",
        D / "plan139.py",
        md(
            "C01.md",
            "Frozen seed sets, 23 configurations, exact parity pairs, 32 train/12 test per lane, two optimizer seeds, masked 256->32 policy/value network, actual heldout root and trained arena, calibration-only routing. Cost ratio is measured wall + thread CPU, not NN equivalence; external child cost not inferred.",
        ),
    ],
)
commit(
    "C02",
    "Map native state, sparse observation and target contracts",
    [
        md(
            "C02.md",
            "Copy opt-in 138 research path; preserve old source. F/J use sparse edge lookup and linear witness; native game history stays exact. New Hex5 no swap, independent OpenSpiel rules check. Add native policy counts/values to receipts and compress actual native planes with deterministic signed hash. B target exact empirical counts; Q target correction from verified J bounds, not empirical N/W edits. Binary little-endian weights consumed by Rust evaluator; legal-mask and inference parity tests.",
        )
    ],
)
commit(
    "C03",
    "Freeze numerical training and evaluation design",
    [
        md(
            "C03.md",
            "Paired training same inputs, initialization, mask, Adam lr=.01 and 32 full-batch epochs; policy CE and value MSE. Baseline B targets actual search and Q teacher correction; identical labels when no useful certificate. Reference B128 independent proxy, external labels on heldout only. Actual terminal WDL only, capped games censored. Seeds disjoint; also exclude exact duplicate feature/history states from test when observed. K138 permanent footprint and true notification not in this bounded implementation.",
        )
    ],
)
