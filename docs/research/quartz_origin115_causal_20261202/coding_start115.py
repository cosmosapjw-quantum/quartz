from checkpoint115 import *
import experiment115 as ex

p = read(D / "PLAN115.json")
assert (
    len(
        {
            o["opening_id"]
            for x in p["panels"].values()
            for o in read(x["path"])["openings"]
        }
    )
    == 64
)
f = md(
    "C01.md",
    """Frozen 12 development and 20 prospective game families, 16+16 common-tail root families, six direct contrasts per game panel, seven intervention roots per family. Same B5, EXIT1 and serial. Fixed32 vs NN16 (visit64), raw/exact readout+stop, pruning. Price 1/128 payoff/own NN, sensitivity0,1/256,1/64; fixed V114 B5 NN16 tails. No realized-cost matching or NI claim. No N1 training this cycle.""",
)
commit(
    "C01",
    "Freeze native factorial and common-tail root panels",
    [f, D / "PLAN115.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
f = md(
    "C02.md",
    """Existing run_reinvest114 and select_core resident path; extend opt-in flags only, reuse actual counted evaluator, same original lower-tree selection and B5 proof. Exact raw/known final readout last-tie max visits unless solved exact values dictate. New select_in_place_filtered root-only eligible mask; no mutation of old wrappers. Existing root certificates common. Receipt includes contract and viable visible indicator per iteration.""",
)
commit("C02", "Map factor switches and exact exclusion to actual search", [f])
f = md(
    "C03.md",
    """Fixed visits32 (NN<=33), hard NN16 incl root (visits<=64), prefix fixed16. Factor flags marker/fixed/raw/prune. Prune only if visible nonloss; original root choice among surviving arms, all-known/win stops exact-on. Raw readout exactly visit last-tie. Common-tail actual deterministic requests, action aliases dedup within physical root, payoff plus own root/tail NN utility. Test prefix identical transitions before stops, actual move legal and budget receipts. No new learned controller on this test data.""",
)
commit("C03", "Specify actual policy and paired tail estimand", [f])
log = RUN / "RED115.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment115.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing causal115 receipt" in log.read_text(), (
    log.read_text()[-4000:]
)
f = md(
    "C04.md",
    """Old native binary on actual new request flags has no causal115 contract receipt; verified RED. Same smoke for GREEN. Two game workers, serial per search, isolated worktree. All earlier branches and data untouched. No external subagent exposed.""",
)
commit(
    "C04",
    "Observe native RED before implementing factor switches",
    [f, D / "experiment115.py", D / "coding_start115.py"],
)
