from checkpoint120 import *
from math120 import *
import math

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin119-frontier-20261202"
    ).split()[0]
    == BASE
)
s = read(P119 / "SOURCE119.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
)
for p, h in s["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in [
    P119 / "REPORT119.json",
    P119 / "AUDIT119.json",
    P119 / "MATHHARNESS119.json",
    P119 / "PLAN119.json",
    P119 / "DIAGNOSTICS119.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN119 / "mcts_demo119",
    P110 / "MATHHARNESS110.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE120.json", src)
w = read(P119 / "MATHHARNESS119.json")
p = w["seq119_proposal"]["masses"]
w["seq120_proposal"] = dict(
    masses={
        "X": p["X"],
        "G": p["G"],
        "J": p["J"],
        "N": p["G"],
        "T": p["D"],
        "A": p["J"],
    },
    evidence_ids=[],
    scope="inherited proposal masses; D and G alias evidence not duplicated. N work-min sign, T fixed mixed, A decision-priced shared obligations",
)
write(D / "MATHHARNESS120.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock Origin119 and distinguish genuine proof obligations",
    """Origin119 G/D alias all new roots and direct arena; J higher work but no clear gain. P2 scoped frozen. New N/T/A proof-obligation selection, X/G/J strong controls. Actual incumbent-conditioned expected decision gain per hypothetical work, not a learned threshold sweep. Same 16 visits B5, exact readout and upper proof budget128. Native agents NOT_RUN serial fallback. New strong evaluator training and cross-path TT deferred to keep attribution and host resource scope.""",
    [D / "SOURCE120.json", D / "checkpoint120.py", D / "theory120.py"],
)
st(
    2,
    "Synthesize proof-number, expected-work and metareasoning sources",
    """Allis/van der Meulen/van den Herik, Proof-number search, AI66 (1994), DOI 10.1016/0004-3702(94)90004-3: exact game value, not provisional minimax. Yoshizoe et al Lambda Depth-First Proof Number Search IJCAI2007 https://ijcai.org/proceedings/2007/387 section3.2, min/sum proof/disproof recurrences in binary AND/OR tree. Randall et al EWS IJCAI2024 https://ijcai.org/proceedings/2024/774 (section3.4 ordering expected loss work divided by loss probability); combines win-rate and proof size, no guarantee transported to finite ternary E5. Callaway et al https://proceedings.mlr.press/r16/callaway18a.html uses myopic and perfect-information limits for computation choice. Primary abstracts/excerpts verified via web, Exa, SciSpace, Parallel; not claiming reproduction of EWS or novelty. Derive exact abstract completion counts below. DAG sharing can overcount sum of obligations: defer shared proof graph; no claim tree counts apply unchanged to DAG.""",
)
st(
    3,
    "Define two distinct ternary proof obligations",
    """For node current mover, p=work to certify +1, m=work to certify -1, not Boolean complement (draw is neither). In currently exposed tree, unqueried leaves can hypothetically be assigned either sign at unit cost; exact +/- terminal zero for same sign and INF opposite, draw both INF; queried depth0 unresolved both INF for bounded architecture only. p=min child m, m=sum child p; forced singleton eligible reduction from 118, missing children unit. INF sentinel1e6 saturating, max possible finite count within depth3 49^3<INF. These are minimal hypothetical remaining exposed-leaf assignments, not actual future oracle-call lower bounds when new subtree structure appears. Exact interval separate, only collapse reaches readout.""",
)
st(
    4,
    "Construct nonaliasing calculation policies and fixed comparisons",
    """N: for each same top2 unknown root arm as G, choose less expensive feasible goal at each step (tie child+1), per-arm64. T: same tree and cap, first child+1 (refute incumbent-like), second child-1 verify. OR goal+ follows child with least positive finite m, AND goal- follows largest required finite p, tie existing first then tactical order. AND order is a deliberately testable fail-fast heuristic, not optimality claim. A: actual incumbent-first candidates as J, shared128, choose feasible branch/goal with score p_latent*max(0,mu'_readout-mu'_incumbent)/work, recompute after each8 queries, STOP if no score above fixed proof price1/4096. Latent binary p=(1+s*q)/2 from prior MCTS surrogate, NOT proof success probability; exact hypothetical sign s=-g changes root readout and mu_i only. Same P/X/G/J readout, same E5 oracle, exact overlay, no extra NN. Compare N/G,T/N,A/J plus A/X; actual two fixed opponent tails. No fit to final data.""",
)
st(
    5,
    "Derive abstract proof work and conditional decision-value proxy",
    """At any exposed tree, define cost as number of independent unqueried leaf assignments required to force target, known exact leaves cost0 if target holds; incompatible or unavailable leaf INF. To certify +1 need one child -1, so minimum; to certify -1 need all children +1, so disjoint subtree costs sum. Induction gives exact abstract completion counts under independent assignment assumption. Repeated game states or newly expanded subtrees violate this count's interpretation as physical effort; no completeness of game solver. Draw exact [0,0] sets both INF. Work pair zero iff matching exact bound for this retained tree. In AND case a single INF means target unattainable within represented available operations, not actual opposite value. Unknown exhausted leaf not false. Each selection with positive finite target has an available query path; updating exact intervals by Origin119 proof ensures soundness.
For current action r, hypothetical certificate s on arm i replaces mu_i with s and exact readout r' (known win, loss exclusion, visit ties). Conditional improvement Delta=max(0,mu'_{r'}-mu'_r); for cert win of other arm this is 1-mu'_r, cert loss of incumbent it is mu'_{r'}+1, cert confirming incumbent or refuting unrelated arm generally zero. Posterior proxy q_i=w_i/(n_i+2), p_latent=(1+s q_i)/2 only valid binary endpoint surrogate; proof success depends on algorithm and budget, unknown. A estimates priority p_latent Delta/work, not calibrated expected VOC or proof of optimality. Full P1 requires actual causal gains and cost. Wolfram verified max identity; independent Python finite checks. FEP operational risk plus acquisition cost, IIT-inspired complementary constraints from OR/AND obligations; not biological quantities. Statistical physics Gibbs mass update remains separate from runtime. Mutation retains prior exact readout and frontier, resurrects decision-related KG idea without using arbitrary learned fit.""",
    [D / "math120.py"],
)
st(
    6,
    "Audit work sentinel, draw, budget and action semantics",
    """Unknown depth0 both INF does not imply draw or opposite sign. Partial AND proof cannot certify loss. Exact evidence from opposite sign still retained. OR min and AND sum on eligible tree, all excluded forced moves rigorously lose. No cycles: moves add one stone; no cross-path merging, depth identity preserved. Unqueried child unit cost optimistic, not work calibrated. A score0 possible even when nonmyopic gain exists; evaluate fixed policies and report. Same prefix physical NN, proof query cap not hard CPU. Check actual query trace and work pair per slice, distinct paths under goal, fixed same-goal partition. Two opponents averaged per root, no duplicate evidence.""",
)
subprocess.run(
    [sys.executable, str(D / "math120.py")],
    check=True,
    stdout=(D / "THEORY_CHECK120.json").open("w"),
)
st(
    7,
    "Execute finite minimax and abstract-work checks",
    """Actual complete reachable 3x3 small game, three goal policies and fixed-goal partition/resume, opposite goal switch monotonicity, exact abstract leaf completion min/sum via enumeration; score and 160 random 7x7 states with original E5 comparison. Preserve distinct goal trace counts. Native parity and actual arena later.""",
    [D / "THEORY_CHECK120.json"],
)
ct = C.Counter()
sources = {}
seen = set()
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN119 / (split + "119.jsonl")
    sources[str(f)] = sha(f)
    for line in f.open():
        r = json.loads(line)
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        d = ((r["arms"]["G"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision117"
        )
        for p0 in (d or {}).get("proofs", []):
            m = p0["move_idx"]
            key = (a, b, m)
            if key in seen:
                continue
            seen.add(key)
            x = Obligation(b, a | 1 << m)
            y = Obligation(b, a | 1 << m)
            z = Obligation(b, a | 1 << m)
            x.run(1, 64)
            y.run(-1, 64)
            z.run(0, 64)
            ct.update(
                branches=1,
                old_exact=int(p0["value"] is not None),
                different_traces=int(x.trace != y.trace),
                different_values=int(x.result() != y.result()),
            )
            for name, t in (("plus", x), ("minus", y), ("workmin", z)):
                l, u = t.result()
                ct[name + "_queries"] += t.queries
                ct[name + "_exact"] += l == u
write(
    D / "HISTORICAL120.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="valid Origin119 G branches, retrospective trace/obligation headroom not policy performance",
    ),
)
st(
    8,
    "Measure actual prior branch polarity differentiation",
    """Run both explicit work goals and cheaper-goal rule on unique prior G branches; count actual trace divergence and sign coverage. No new credit for old test data. If distinct, implement matched native; no forced training. Prior A failures and P1 objective preserved.""",
    [D / "HISTORICAL120.json"],
)
st(
    9,
    "Bind work recurrence and root decision price to actual native",
    """Extend Frontier119 with reverse-index work table and directed step120, shared existing query/refresh and proof bounds. Receipt records before/after obligation pair per slice, exact query path identities and controller priority. Bit26 marks new kind10 N,11 T,12 A with bit30+29, low mode bits; old flags unaffected. Python independent full scheduler replay. Use two root panels24+24,16 arena starts (4 contrasts),8 transfer starts on two prior scratch models, same evaluator and two tails. No cross-path sharing or fit.""",
)
st(
    10,
    "Close scoped theory and hand off runnable native research",
    """R1-R10 scoped complete; C1-C10 actual RED/GREEN, development and prospective roots, paired games and cost, exact raw audit, per-stage publications. No GPU or strong new evaluator training. Native agents unavailable. No automatic Origin121.""",
)
