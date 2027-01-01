from checkpoint142 import *

e = read(D / "ENGINES142.json")
p = dict(
    lanes=e["lanes"],
    train_seeds=list(range(1421000, 1421064)),
    calibration_seeds=list(range(1422000, 1422024)),
    test_seeds=list(range(1423000, 1423024)),
    arena_seeds=[1424000, 1424001],
    native_arena_seeds=[1425000, 1425001],
    rapfi_arena_seeds=list(range(1425000, 1425012)),
    optimizer_seeds=[1427, 1428],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "K", "A25", "D", "DP", "DV", "W0"],
    eligible=["A25", "D", "DP", "DV"],
    selector="K vs candidates on matched teacher-debit rows; both seeds >=1% B256 loss improvement vs K, else K; W0 and cheap B separate",
    a1_models=["X1", "41", "101", "211"],
    a1_gates=[[16, 6500], [16, 8500], [32, 6500], [32, 8500]],
    a1_cal_roots=12,
    a1_arena_pairs=8,
    a1_gate_choice="at least 3 actual gate triggers, total physical rows decrease, no excess count of decisions outside reference near-top visit set (>=.5*max reference visit probability), no worse exact immediate-win/block safety on calibration; select maximal physical savings; else no gate. Finite visit proxy not value.",
    a1_comparisons=["C3LI:A1", "V:A1", "VC:C3LI", "VC:A1"],
    ni_margin=0.05,
    cost_ratio=0.70,
    bootstrap_draws=4000,
    scope="bounded pilot, historical P2 separate; 23 native lanes, 64 train/24 cal/test, shared on-policy prefix on half; actual K target physical evaluator calls B+J, matched rows only; H packed registry and A4 block allocation. All 4 verified NN7 models; no research-grade claim.",
)
write(D / "PLAN142.json", p)
commit(
    "C01",
    "Freeze A1 same-evaluator pilot and equal-debit learning contracts",
    [
        D / "PLAN142.json",
        D / "plan142.py",
        md("C01.md", p["scope"] + "\n" + p["a1_gate_choice"]),
    ],
)
commit(
    "C02",
    "Bind actual historical search_nn request and synchronous native debit paths",
    [
        md(
            "C02.md",
            "A1 unmodified config and batch evaluator; optional scoped request slot/share_bp, one-shot parallel latch, actual final drain and physical row counters. K buys actual B+J calls with visit safety cap512; no dummy work. N/H exact same root history and proof. New native MLP format unchanged.",
        )
    ],
)
commit(
    "C03",
    "Define finite calibration and scientific acceptance",
    [
        md(
            "C03.md",
            "Two-stage calibration/arena distinct canonical 4-ply families, 4 fixed model hashes. A1 cost and score thresholds inherited from historical prereg; pilot bootstrap and scope. K exact call match per row or exclude; B-certified alias single call. Training cost and trajectory generation measured separately; K selection frozen before test. Actual block KG m=4 under fractional beta pseudo-model, not posterior guarantee.",
        )
    ],
)
