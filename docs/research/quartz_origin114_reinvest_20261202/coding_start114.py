from checkpoint114 import *
import experiment114 as ex

p = read(D / "PLAN114.json")
assert (
    len(
        {
            o["opening_id"]
            for x in p["panels"].values()
            for o in read(x["path"])["openings"]
        }
    )
    == 48
)
f = md(
    "C01.md",
    """Frozen serial B5 proof backend, matched hard NN caps 16/32/64 and 4B visit limits. Six dev contrasts, six prospective contrasts, four frozen scratch evaluators transfer on 12 families. A1V shares resource/readout rule but no proof; B5 fixed-visit controls at32/64/128; V/Q/J/K/H all same proof backend, exact root stop. 48 fresh opening families excluding available historical starts. No exact realized CPU equality claimed.""",
)
commit(
    "C01",
    "Freeze new NN-budget, fixed-visit and evaluator-transfer contrasts",
    [f, D / "PLAN114.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
f = md(
    "C02.md",
    """Native path execute_search Quartz -> new serial loop; existing CountingEvaluator includes initial root, one expand/eval per iteration. select_core optional visible forced index, normal wrappers pass None; existing scratch and backprop untouched. Exact child value sign flip, actual final recommendation consumed by best_move. Telemetry in MetaTelemetry optional per-search receipt, root certificates bypass as before. No default path or backend modification.""",
)
commit(
    "C02", "Map hard resource and acquisition decisions to actual MCTS interfaces", [f]
)
f = md(
    "C03.md",
    """Fixed B>=1, visit limit4B, 16-visit prefix, q=s/(n+2), independent endpoint surrogate, smoothed cost 1/8+(paid+1)/(attempt+2), positive score only. J unpriced KG, K priced KG, H predictive information. Root exact solved stop common. Legal all-known requires complete candidate coverage. Materialized unknown arms only for forced choice; default standard PUCT otherwise. Full step receipt records n,w before/after, actual NN and selected root index, predicted rate/mean and information score; no outcome fitting.""",
)
commit(
    "C03",
    "Specify bounded controller, same-backend comparisons and actual receipts",
    [f],
)
log = RUN / "RED114.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment114.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing reinvest114 receipt" in log.read_text(), (
    log.read_text()[-4000:]
)
f = md(
    "C04.md",
    """Actual prior binary through same native NN request fails new reinvest receipt (RED before Rust change). Same smoke for GREEN. Two game workers, dedicated isolated build, serial per search. Prior frozen binary and models untouched. Pilot sizes limited; no new training, CPU cap or parallel resource claim.""",
)
commit(
    "C04",
    "Observe real native request RED before implementation",
    [f, D / "experiment114.py", D / "coding_start114.py"],
)
