from checkpoint147 import *

p = dict(
    lanes=read(D / "ENGINES147.json")["lanes"],
    train_seeds=list(range(1471000, 1471064)),
    calibration_seeds=list(range(1472000, 1472024)),
    acceptance_seeds=list(range(1472500, 1472524)),
    test_seeds=list(range(1473000, 1473024)),
    arena_seeds=[1474000, 1474001],
    native_arena_seeds=[1475000, 1475001],
    rapfi_arena_seeds=list(range(1475000, 1475012)),
    optimizer_seeds=[1477, 1478],
    epochs=48,
    hidden=32,
    input=256,
    lr=0.08,
    adam_lr=0.01,
    arms=["B", "J", "E", "X", "P", "S", "U", "G", "D", "T", "R", "BA", "XA"],
    eligible=["X", "S", "U", "G", "D", "T", "R"],
    aux_beta=0.5,
    aux_cap=4,
    selector="both seeds >=1% finite root-reference loss gain vs B, nonnegative vs J and E; SGD only; else B",
    risk="V disabled all lanes, previous failure; fixed short controls and exact oracle reference; no refit",
    allocation="AC fit per lane and legal branch stratum <=32 vs >32. A/AH equal-call C/CH actual calibration; require >=8 roots, >=4 informative (> .1 reference range), >=1 changed decision, mean gain>0, worst loss<=.1 and total CPU<=1.05 control; choose largest mean gain then cheaper, else B. TTT exact independent oracle; others finite proxy. Frozen before new test, no refit. AC/CC actual execution; reference labels not runtime inputs.",
    trust="D/T/R stable root step grid 1,.5,.25,.125,0 eta=.08, no root increase beyond1e-7. At base exact auxiliary gradient, trial gamma*eta times same grid. T strict, R allowance .25 of actual root loss decrease; accept first feasible nonincreasing A. Record all losses/scale/forward calls. D no auxiliary, G old protect. Separate Adam BA/XA .01 matched. S soft .25 known support.",
    balanced="separate TTT 24 each W/D/L per train/test, board and feature disjoint primary and prior balanced panels, real native B64 labels; B/E/X/U/D/T/R and BA/XA if feasible; conditional diagnostic only",
    profile="heaptrack new isolated cap256 process, LX/TL same 4 roots per lane in tictactoe,gomoku7,gravity_connect4,hex5,chess,go9_cn,rapfi15. Profile main process heap requested bytes and allocation calls; not RSS nor Rapfi child heap; do not compare instrumented timings to uninstrumented.",
    scope="23 actual native configs, 64 train/24 fit/24 acceptance/24 test, TL actual evaluator boundary validation and same record parity, OX/LX preserved. Actual cost and paired controls, train/test models and external engines. No A1 production change.",
)
write(D / "PLAN147.json", p)
write(
    D / "STOP147.json",
    dict(native={l: dict(choice=None) for l in p["lanes"]}, scope=p["risk"]),
)
commit(
    "C01",
    "Freeze token validation and constrained learning experiment",
    [
        D / "PLAN147.json",
        D / "STOP147.json",
        D / "plan147.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Bind authentic evaluator receipt to token and exact proof",
    [
        md(
            "C02.md",
            "Capture token checks actual scratch state's raw policy set and finite value. Typed path identity, selected full replay, exact facts verified independently. OX/LX/TL record equality, physical calls and no fake visits.",
        )
    ],
)
commit(
    "C03",
    "Freeze stable-step, auxiliary budget and measured allocation policy",
    [md("C03.md", p["trust"] + "\n" + p["allocation"] + "\n" + p["profile"])],
)
