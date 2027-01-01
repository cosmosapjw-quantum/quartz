from checkpoint150 import *

p = dict(
    lanes=read(D / "ENGINES150.json")["lanes"],
    train_seeds=list(range(1501000, 1501048)),
    calibration_seeds=list(range(1502000, 1502016)),
    acceptance_seeds=list(range(1502500, 1502516)),
    test_seeds=list(range(1503000, 1503016)),
    arena_seeds=[1504000, 1504001],
    optimizer_seeds=[1507, 1508],
    epochs=48,
    hidden=32,
    input=256,
    lr=0.08,
    adam_lr=0.01,
    aux_beta=0.5,
    arms=[
        "B",
        "J",
        "E",
        "X",
        "P",
        "S",
        "S5",
        "D",
        "R",
        "L",
        "K",
        "M",
        "H2",
        "DG",
        "DT",
        "DX",
        "BA",
        "EA",
        "XA",
    ],
    eligible=["D", "R", "L", "K", "M", "H2", "DG", "DT", "DX", "X", "S", "S5"],
    selector="same as149 both seeds >=1% outer cal finite root loss vs B and nonnegative vs J/E, choose mean gain, else B. Separate exact decision objective; no strength from calibration.",
    inner="train index modulo4==0 held-in inner; exclude all inner root and expansion keys from fit. All arms same fit root/aux data. Direct regret fit uses only independently exact or certified partial rows in fit roots and selected fit exact internal states; inner for guard only.",
    direct="DG stable root step plus direct exact expected regret gradient, partial CE to safe half-dominance transfer; DT same exact rows Gibbs tilt beta ln2 and partial same target; DX add value-only exact auxiliary gradient. Finite grid alpha 1,.5,.25,.125,0 with root budget .25 gain, actual mean fit paired upper<=1e-7 and inner upper<=1e-7 if informative, require direct objective nonincrease. Empty decision set fallback D, DX fallback K. Preserve E/X and EA/XA.",
    historical="Fit per game-family historical K actually tried 148, validate 149 grouped trajectory units; features proposed gain s*alpha, log norm and root budget support. Frozen nearest-bin mean shrunk toward pooled; empirical lower/upper calibration residual by whole lane/seed, no confidence claim. Price .02 WDL-proxy per CPU-second, old measured whole-step time conservative proxy not marginal cost. Gate skip only supported upper<0; fallback K otherwise. Actual new trial-only and total CPU measured.",
    lean="LE count-only legacy summary; legacy payload null explicit schema; DV full record, LE retained expansion equality. Fresh test reverse DV/LE pairs, actual heaptrack 7 representative lanes cap256.",
    probe="Small exact domains, cal96 accept48 test96 each. Shared actual prefix12, P0 stop, PO ordinary <=4 additional evaluator calls, PT challenger <=4, PP <=96 paid proof nodes, PH proof+ordinary <=4. Fixed visit cap44 and separate actual CPU costs. PR prestate gap strata <=.25 / >.25, route from exact cal (no oracle at runtime) with empirical mean gain - .02*extra eval - .02*positive extra CPU ms, require n>=8, positive net, mean exact regret gain>=0. Acceptance veto if nonpositive net or negative gain. Freeze before test. Evaluate all rows and informative subset, no conditioning on equal calls.",
    balanced="Fresh probe exact conditional diagnostic late Hex/C4/TTT, train from calibration probe and test from test probe disjoint typed board/features including main data. Equal class counts where >=4 each; no artificial draws. Actual B/E/X BA/EA/XA. No main selection.",
    scope="Bounded new native panel48/16/16/16 all23, two actual model seeds 48 updates, exact and finite reference separate, actual B/Q Rust inference and arena. Real compatible external engines and four NN7 pilots. Native old CLI preserved; production parallel and generalized Chess960 not in this slice.",
)
write(D / "PLAN150.json", p)
commit(
    "C01",
    "Freeze direct decision learner and resource purchase experiment",
    [
        D / "PLAN150.json",
        D / "plan150.py",
        md("C01.md", p["scope"] + "\n" + p["selector"]),
    ],
)
commit(
    "C02",
    "Map direct gradients and lean evidence output",
    [md("C02.md", p["inner"] + "\n" + p["direct"] + "\n" + p["lean"])],
)
commit(
    "C03",
    "Freeze actual purchase alternatives and historical gate",
    [md("C03.md", p["historical"] + "\n" + p["probe"] + "\n" + p["balanced"])],
)
