from checkpoint144 import *

p = dict(
    lanes=read(D / "ENGINES144.json")["lanes"],
    train_seeds=list(range(1441000, 1441064)),
    calibration_seeds=list(range(1442000, 1442024)),
    acceptance_seeds=list(range(1442500, 1442524)),
    test_seeds=list(range(1443000, 1443024)),
    arena_seeds=[1444000, 1444001],
    native_arena_seeds=[1445000, 1445001],
    rapfi_arena_seeds=list(range(1445000, 1445012)),
    optimizer_seeds=[1447, 1448],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "R", "I", "X", "P"],
    eligible=["X", "P"],
    aux_beta=0.5,
    aux_cap=4,
    selector="both seeds >=1% root B256 reference loss improvement vs B, nonnegative vs paired empirical interior I; else B",
    risk_slots=[12, 32],
    risk_prices=[0.02, 0.04],
    risk_eps=[0.75, 1.25],
    risk_fit=">=4 informative stops (competitor reference spread >.1 in either batch), positive savings, zero paired >.1 violation, mean <=.02; maximize savings then low risk; fit only",
    risk_accept="same criteria on independent acceptance; no refit",
    allocation="maximize total conditional Beta KG_m-.005*m (logical debit), actual m=1/2/4/8 iterations; C actual call matching cap512",
    scope="64 train,24 fit/accept/test each all23, same-state interior I/X/P, OX exact extraction, M0 manual control, O/S timing reversed, B12/B32 fixed-short controls, longer rollout child references (16/32), real Rapfi and external engines, no A1 rerun. No default promotion.",
)
write(D / "PLAN144.json", p)
commit(
    "C01",
    "Freeze interior learning and observer-only control",
    [
        D / "PLAN144.json",
        D / "plan144.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Bind typed fact replay to actual node statistics",
    [
        md(
            "C02.md",
            "After exact proof validation, replay nonterminal path, require expanded matching legal edges and positive child visits. Export feature, actor, typed suffix, counts/Q, exact value, known optimal support. I/X/P share every auxiliary state, cluster-normalized beta. No extra evaluator.",
        )
    ],
)
commit(
    "C03",
    "Freeze matched cost and decision criteria",
    [
        md(
            "C03.md",
            "M0/O same manual loop, OX extraction separate clocks. Fixed B12/B32 and V absolute-risk plus price with discrimination requirement. A net finite-block KG vs C exact calls, all physical debit and matched traces. Separate model freeze and prospective holdout.",
        )
    ],
)
