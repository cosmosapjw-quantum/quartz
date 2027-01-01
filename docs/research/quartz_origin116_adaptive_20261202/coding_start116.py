from checkpoint116 import *
import experiment116 as ex

p = read(D / "PLAN116.json")
assert (
    len({o["sha"] for x in p["panels"].values() for o in read(x["path"])["openings"]})
    == 76
)


def st(i, note, body, files=[]):
    f = md(f"C{i:02d}.md", body)
    commit(f"C{i:02d}", note, [f, *files])


st(
    1,
    "Freeze depth-stratified root and direct arena panels",
    """36 development and 24 prospective nonterminal unresolved root boards stratified depths4/6/8/10/12/14. 16 separate fresh 4-stone arena families. Prior exact D4 starts and actual core trajectories from 111-115 plus prior causal trajectories excluded, not all historical deeper states. Same EXIT1, B5, serial, fixed tail, exact stop/readout ablations and P/C/F/A. Price1/128 and ridge hyperparameters fixed before outcomes. No population inference.""",
    [D / "PLAN116.json", *[Path(x["path"]) for x in p["panels"].values()]],
)
st(
    2,
    "Map exact checkpoint and focused computation to native tree",
    """Existing run_reinvest114, causal115 fixed cap, select_in_place_filtered optional forced root. New policy116 bits opt-in, independent exact readout and early stop. At t16 snapshot all materialized arm n,w,exact,paid/attempt and actual visible set, choose two-step focus, record features and selected action. A decision only once, no rerun prefix or tail at runtime. Old flags unaffected.""",
)
st(
    3,
    "Specify two-step focus, native feature and ridge contracts",
    """P stops at16, C/F/A cap32, F forces selected unknown root twice only if positive g2, R/U full32 no new exact stop; R exact final readout U raw. Same lower-tree MCTS, pre-root certificates. Ridge on paired terminal utility dev only, seven features, independent Python snapshot crosscheck, generated weights and two binary identities. Fixed final model before test; actual A vs chosen fixed branch same root receipts; no oracle consumed by engine.""",
)
log = RUN / "RED116.log"
with log.open("w") as o:
    r = subprocess.run(
        [str(ex.PY), str(D / "experiment116.py"), "smoke", "old"],
        cwd=ROOT,
        stdout=o,
        stderr=subprocess.STDOUT,
    )
assert r.returncode != 0 and "missing adaptive116 receipt" in log.read_text(), (
    log.read_text()[-3000:]
)
st(
    4,
    "Observe real native RED and preserve execution boundary",
    """Old binary lacks new native contract at actual NN request; RED observed before edits. Same smoke for GREEN. Dedicated worktree/build directory, existing frozen CPU venv (project worktree venv not present), two workers max. No external compute, no native agent, no new evaluator training.""",
    [D / "experiment116.py", D / "coding_start116.py"],
)
