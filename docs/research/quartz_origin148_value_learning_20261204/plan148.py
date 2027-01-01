from checkpoint148 import *

p = dict(
    lanes=read(D / "ENGINES148.json")["lanes"],
    train_seeds=list(range(1481000, 1481064)),
    calibration_seeds=list(range(1482000, 1482024)),
    acceptance_seeds=list(range(1482500, 1482524)),
    test_seeds=list(range(1483000, 1483024)),
    arena_seeds=[1484000, 1484001],
    native_arena_seeds=[1485000, 1485001],
    rapfi_arena_seeds=list(range(1485000, 1485012)),
    optimizer_seeds=[1487, 1488],
    epochs=48,
    hidden=32,
    input=256,
    lr=0.08,
    adam_lr=0.01,
    arms=[
        "B",
        "J",
        "E",
        "X",
        "P",
        "S",
        "S5",
        "U",
        "G",
        "D",
        "T",
        "R",
        "L",
        "K",
        "BA",
        "EA",
        "XA",
    ],
    eligible=["X", "S", "S5", "P", "U", "G", "D", "T", "R", "L", "K"],
    aux_beta=0.5,
    aux_cap=4,
    selector="both seeds >=1% outer-calibration finite root loss gain vs B and nonnegative vs J/E, SGD only; select max mean gain, else B. Soft alpha inner-only choice among X/S/S5/P reported separately, no alias credit.",
    inner="families train_seed index divisible by4 reserved (16 roots nominal); unique inner roots first, exclude their exact history/features and all selected inner auxiliary rows from fit. Dedup fit roots and aux. All arms fit identical roots and pair count. Inner loss uses actual B64 root target not oracle. Outer calibration never used in updates.",
    risk="V disabled, previous failure. Fixed short controls and exact reference; no refit.",
    allocation="A/AH fit contract preserved from147, actual common-prefix branch probes as separate bounded diagnostic, no new adaptive activation from probe test. Use TTT/late Hex/C4 exact outcomes where feasible. AC frozen fit before holdout.",
    trust="D/T/R as147; L stable root base and finite grid auxiliary actual train budget .25 gain plus inner V nonincrease and A nonincrease. K same root base, one trial alpha=clip(s/h,0,1), s=inner gradient dot d; h=max(1e-8, curvature_scale*||d||²), initial curvature_scale1, after positive alpha estimate observed residual, clip normalized positive curvature to [1e-3,1e3], EMA .5; reject fallback. Per-step measured CPU and all trial losses. S5 .5 and EA actual Adam raw same state.",
    profile="heaptrack seven representative lanes each TL/CA, cap256 four fresh roots, actual main process allocations/peak. No child memory or production parallel claim.",
    balanced="TTT independent 24 each W/D/L per split excluding main and earlier balanced boards; actual B64. Same primary fit subset, B/E/X/D/T/R and BA/EA/XA two seeds; no main selection. Additional acquisition cost explicit.",
    scope="All23 native configurations fresh seed panels and real external engines, native compact arena CA, matched TL/CA reverse timing, actual neural training and games, four NN7 models. No production defaults or A1 parallel trial.",
)
write(D / "PLAN148.json", p)
write(
    D / "STOP148.json",
    dict(native={l: dict(choice=None) for l in p["lanes"]}, scope=p["risk"]),
)
commit(
    "C01",
    "Freeze compact receipt and inner-only learning comparisons",
    [
        D / "PLAN148.json",
        D / "STOP148.json",
        D / "plan148.py",
        md("C01.md", p["scope"] + "\n" + p["inner"]),
    ],
)
commit(
    "C02",
    "Map paid expansion to compact suffix and ordered spans",
    [
        md(
            "C02.md",
            "Preserve TL raw validation and exact typed facts. Compact CA immutable per-search vector ranges, inline suffix<=3, valid policy order unchanged, invalid counted without retaining policy. Selected records rebuilt and independently replayed.",
        )
    ],
)
commit(
    "C03",
    "Freeze value-of-learning and measured intervention contracts",
    [md("C03.md", p["trust"] + "\n" + p["allocation"] + "\n" + p["profile"])],
)
