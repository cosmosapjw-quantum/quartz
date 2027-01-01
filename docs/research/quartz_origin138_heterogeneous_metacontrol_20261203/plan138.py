from checkpoint138 import *

eng = read(D / "ENGINES138.json")
old = read(
    ROOT / "docs/research/quartz_origin137_memory_metacontrol_20261203/PLAN137.json"
)
assert sha(old["model"]) == old["model_sha"]
lanes = eng["native_configs"] + ["gravity_connect4", "rapfi15"]
# Equal numbers of new deterministic legal-history seeds per configuration.
# Rule variants are nested in game family; no macro pseudoreplication.
P = dict(
    lanes=lanes,
    arms=["B", "S", "P", "T", "R", "M"],
    calibration_seeds=list(range(138100, 138104)),
    holdout_seeds=list(range(138200, 138206)),
    arena_seeds=[138300, 138301],
    arena_plies=12,
    proof_depth=3,
    observed_depth=3,
    observed_cap=192,
    probe_cap=96,
    slots=[4, 12],
    evaluator="seeded_short_rollout_depth6; Rapfi separate freestyle15 NNUE",
    model=old["model"],
    model_sha=old["model_sha"],
    scope="bounded same-evaluator per-lane actual native MCTS; fixed controlled two-own-move prefixes, capped actual games; TTT and gravity C4 exact labels where available, no other game-theoretic WDL inferred. Independent families are generated history seeds within a game/rule/evaluator, exact same histories per arms; game-family balanced. Common immediate terminal guard charged in all arms. B budget is visits (evaluator count observed), not original A1 NN cap; no promotion.",
)
write(D / "PLAN138.json", P)
commit(
    "C01",
    "Freeze all game configurations and heterogeneous cohort",
    [
        D / "PLAN138.json",
        D / "plan138.py",
        md(
            "C01.md",
            "All 19 native configs plus gravity C4 and Rapfi evaluator lane. 4 calibration seeds, 6 heldout seeds, two own-move controlled histories; 2 color-swapped arena families per lane with 12-ply cap. ShortRollout6 fixed seed; Rapfi actual neural evaluator separate. Visits cap16/32 (Go19 8/16); exact evaluator calls observed, no claim NN for rollout. Same immediate terminal guard all arms. External files hash locked. Old X1 fixtures reproduction only.",
        ),
    ],
)
commit(
    "C02",
    "Bind exact path memory and independent native game interfaces",
    [
        md(
            "C02.md",
            "Use actual GameState legal transitions/outcome, typed Move history rooted at immutable initial state, no TT hash as proof identity. MCTS tree edges used only as hints; validate legal and terminal at real state before sound facts. Exact winning child suffices; loss/draw require all child exact. Unknown retained for incomplete branch. Memory R/M retains only authentic facts; per-search proof cap, bounded capacity, export fact DAG for independent checker. Rapfi bridge prior branch extraction (no third-party source) and external C4 oracle separate.",
        )
    ],
)
commit(
    "C03",
    "Freeze budgets, stop witnesses, cost and evidence semantics",
    [
        md(
            "C03.md",
            "B/S/P/T/R/M same ordinary PUCT, no internal empirical changes. S/R observed tree at slots4/12 and final, P/T/M one paid proof attempt at slot4, max96 exact-state inspections; cap192 observed total; common immediate terminal guard counts separately. T prequery branching/cost gate only, not calibrated posterior. Early stop only sound root action witness. Record actual evaluator/visits/state checks, applies/legal calls, wall and thread CPU; memory uses exact history. Arena truncated outcomes censored, proxy quality not minimax. Z direct-root repair and M138 second-purchase-disabled old fixtures independent of new heterogeneous stats.",
        )
    ],
)
