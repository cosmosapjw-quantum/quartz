from checkpoint140 import *

e = read(D / "ENGINES140.json")
p = dict(
    lanes=e["lanes"],
    train_seeds=list(range(1401000, 1401064)),
    calibration_seeds=list(range(1402000, 1402024)),
    test_seeds=list(range(1403000, 1403024)),
    arena_seeds=[1404000, 1404001],
    optimizer_seeds=[1407, 1408],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "A25", "A50", "A100", "W0", "W50", "G", "C"],
    eligible=["A25", "A50", "A100", "G", "C"],
    weighted="W0 vs W50 both weight 1+3*changed; excluded from natural selection",
    beta=0.5,
    epsilon_quantile=0.9,
    selector="both seeds >=1% relative B128 proxy loss improvement on calibration; select highest mean, else B",
    stop_slots=[12, 32],
    stop_shares=[0.35, 0.5, 0.65, 0.8],
    min_stops=4,
    stop_selection="one slot/share per lane, zero total excess disagreement to B128 vs B64 calibration, maximize saved evaluator calls, else no stop",
    scope="actual supervised small CPU training; 23 configs, 6 game families; independent prospective test after calibration freeze; E preflight not event notifications; exact oracle and external finite references separate; no production promotion",
)
write(D / "PLAN140.json", p)
commit(
    "C01",
    "Freeze matched soft teacher and empirical stopping design",
    [
        D / "PLAN140.json",
        D / "plan140.py",
        md(
            "C01.md",
            "64 train,24 calibration,24 test per lane; 2 seeds, 32 updates, natural soft/Gibbs and separately matched weighted contrast. Actual V64 stops only at frozen 12/32 share thresholds; B128 reference proxy. E/F terminal-hint gate test. Same evaluator per search contrast.",
        ),
    ],
)
commit(
    "C02",
    "Map theory to native search and shared model format",
    [
        md(
            "C02.md",
            "Use existing native 139 rule adapters and exact facts; copy opt-in module; add real root Q, prefix best/share/eval receipt and E preflight counter. QZ139MLP same native encoder and legal mask. Actual V runtime stop, not offline simulated saving. No N/W modification.",
        )
    ],
)
commit(
    "C03",
    "Define numerical and comparison contracts",
    [
        md(
            "C03.md",
            "Fixed beta .5; epsilon empirical 90th percentile of shared-visited max discrepancy B64 vs B128; C gate conservative proxy, not exact guarantee. Natural model selector calibration only, W0/W50 same tilted distribution. Preserve holdout exact/external labels outside training. Game cost and child CPU measured. No forced notification parity.",
        )
    ],
)
