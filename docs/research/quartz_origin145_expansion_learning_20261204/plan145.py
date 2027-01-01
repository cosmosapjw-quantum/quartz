from checkpoint145 import *

p = dict(
    lanes=read(D / "ENGINES145.json")["lanes"],
    train_seeds=list(range(1451000, 1451064)),
    calibration_seeds=list(range(1452000, 1452024)),
    acceptance_seeds=list(range(1452500, 1452524)),
    test_seeds=list(range(1453000, 1453024)),
    arena_seeds=[1454000, 1454001],
    native_arena_seeds=[1455000, 1455001],
    rapfi_arena_seeds=list(range(1455000, 1455012)),
    optimizer_seeds=[1457, 1458],
    epochs=32,
    hidden=32,
    input=256,
    lr=0.01,
    arms=["B", "J", "E", "X", "P"],
    eligible=["X", "P"],
    aux_beta=0.5,
    aux_cap=4,
    selector="both seeds >=1% finite root-reference loss gain vs B, nonnegative vs J and E, else B",
    risk="disabled all lanes; prior independent acceptance failed. Fixed F12/F32 and exact oracle controls; no risk gate re-fit.",
    allocation="one-arm frozen-competitor finite-horizon Beta Bellman, price .01 utility per logical iteration, at slot12 re-evaluate all root arms after each actual forced iteration, at most8; ordinary continuation; C actual-call match cap512",
    scope="64 train,24 calibration/acceptance/test all23, raw expansion receipts depth1..3, exact selected and unproven ordinary paired same root/depth-preferred. Equal calls, count, parent mass and optimizer updates J/E/X/P; no exact CPU match. B/M0/O/OS reversed timing, OX capture+export separate. Actual models and native arenas, 40 small exact roots and compatible external engines, X1 fixtures. No new A1 trial or allocator measurement.",
)
write(D / "PLAN145.json", p)
write(
    D / "STOP145.json",
    dict(native={l: dict(choice=None) for l in p["lanes"]}, scope=p["risk"]),
)
commit(
    "C01",
    "Freeze real first-expansion receipts and finite-horizon feedback",
    [
        D / "PLAN145.json",
        D / "STOP145.json",
        D / "plan145.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Map physical evaluation to typed-path acquisition and exact labels",
    [
        md(
            "C02.md",
            "Use e.evaluator.evaluate once then expand_with_result_in_place, actual debit delta1, selected path depth<=3. Raw prior/value kept before publication; exact labels from verified facts only. Match ordinary receipt without proof by depth, current actor preferred. No fabricated child visits.",
        )
    ],
)
commit(
    "C03",
    "Freeze stream, cost and feedback controls",
    [
        md(
            "C03.md",
            "Same-loop O/OS/M0, one scan terminal edge hints, identical rule replay and cap. OX capture overhead separate. A one-arm Bellman horizon8, re-evaluate actual root belief after each purchase; C ordinary exact-call comparator. V off; fixed controls and 40 exact roots. Pre-test training freeze, no test selection.",
        )
    ],
)
