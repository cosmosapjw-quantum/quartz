from checkpoint146 import *

p = dict(
    lanes=read(D / "ENGINES146.json")["lanes"],
    train_seeds=list(range(1461000, 1461064)),
    calibration_seeds=list(range(1462000, 1462024)),
    acceptance_seeds=list(range(1462500, 1462524)),
    test_seeds=list(range(1463000, 1463024)),
    arena_seeds=[1464000, 1464001],
    native_arena_seeds=[1465000, 1465001],
    rapfi_arena_seeds=list(range(1465000, 1465012)),
    optimizer_seeds=[1467, 1468],
    epochs=48,
    hidden=32,
    input=256,
    lr=0.08,
    arms=["B", "J", "E", "X", "P", "U", "G", "W"],
    eligible=["X", "P", "U", "G", "W"],
    aux_beta=0.5,
    aux_cap=4,
    selector="both seeds >=1% finite root-reference loss gain vs B, nonnegative vs J and E, else B",
    risk="disabled all lanes; prior independent acceptance failed; fixed short controls and exact reference; no refit",
    allocation="Origin145 A plus AH subtract .02 from positive one-arm Bellman score when switching from last purchased branch; preserve no-purchase option. Actual call match C and CH. Fit-only descriptive gain/cpu by lane, no deploy",
    balanced="TTT separate exhaustive minimax sampling 24 unique fresh feature+history per class for each train/test split; real native B64 teacher on each state; root-only B, raw auxiliary E, exact value X and protected G, matched sample count and optimizer steps. Conditional class panel not representative.",
    scope="all23 native configurations, actual compatible external engines; 64 train,24 calibration/acceptance/test, actual matched models and games. LX vs OX selected record parity and reversed timing, M0/OS controls. No new A1 parallel test or global risk claim.",
)
write(D / "PLAN146.json", p)
write(
    D / "STOP146.json",
    dict(native={l: dict(choice=None) for l in p["lanes"]}, scope=p["risk"]),
)
commit(
    "C01",
    "Freeze lazy receipt and protected learning comparisons",
    [
        D / "PLAN146.json",
        D / "STOP146.json",
        D / "plan146.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Bind typed paths and pre-materialization selection",
    [
        md(
            "C02.md",
            "Validate all raw paid receipts, index by exact path and scalar proof label. Select same ordered class/discrepancy and depth-matched pairs as eager, materialize only selected. Record identical semantic receipts, export and JSON encoding clocks separately. No new evaluator.",
        )
    ],
)
commit(
    "C03",
    "Freeze actual SGD and switching controls",
    [
        md(
            "C03.md",
            "Common full-batch SGD48 lr.08; U auxiliary exact value only, G projection plus actual finite root-only trial guard, W within-parent class weights. E/X/P state equality, J same sample count and parent mass. Balanced TTT independent actual oracle panel. A and AH same-call matched controls. No test-based selection.",
        )
    ],
)
