from checkpoint124 import *
from math124 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin123-dynamic-20261202"
    ).split()[0]
    == BASE
)
s = read(P123 / "SOURCE123.json")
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
    P123 / x
    for x in (
        "REPORT123.json",
        "AUDIT123.json",
        "DIAGNOSTICS123.json",
        "MATHHARNESS123.json",
        "PLAN123.json",
        "BOOKS123.json",
        "TELESCOPE_SUMMARY123.json",
    )
] + [
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN123 / "mcts_demo123",
    RUN123 / "TELESCOPE123.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
src["books"] = read(P123 / "BOOKS123.json")
src["books_scope"] = (
    "Prior verified source anchors inherited; no new book pages claimed. Decision distortion and fixed-policy causal contrast reused from Origin123."
)
write(D / "SOURCE124.json", src)
w = read(P123 / "MATHHARNESS123.json")
m = w["seq123_proposal"]["masses"]
w["seq124_proposal"] = dict(
    masses={"T": m["T"], "X": m["X"], "W": m["T"], "K": m["T"], "I": m["T"]},
    evidence_ids=[],
    scope="equal inherited prior T for three semantic refinements, no duplicate historical credit",
)
write(D / "MATHHARNESS124.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock actual parent and preserve baseline decisions",
    """Origin123 B/H lost two rare decisions; one actual advantage -267/128 overwhelms seven gains. New exact decision-preserving T optimization on same B5 and 16 visits, no learned cutoff. Preserve original P2 and all user working states. W incremental obligation table; K W plus no-certificate tail bound; I K plus readout invariance at first16 boundary. X/T controls. New fresh baseline T/X reached roots, direct paired games and prior evaluator transfer. Native agents NOT_RUN serial fallback; no new strong evaluator training or broad P2 guarantee.""",
    [D / "SOURCE124.json", D / "checkpoint124.py", D / "theory124.py"],
)
st(
    2,
    "Ground proof work and metalevel action value",
    """Allis et al Proof-number search AI66 (1994), DOI10.1016/0004-3702(94)90004-3, min/sum leaf obligations not interim minimax; van den Herik/Winands 2008 survey https://dke.maastrichtuniversity.nl/m.winands/documents/pnchapter.pdf; Randall et al EWS IJCAI2024 https://www.ijcai.org/proceedings/2024/774, expected work estimate not exact remaining CPU. Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html and Hay et al https://arxiv.org/abs/1408.2048, computation valued by eventual action, not independent leaf entropy. Checked official abstracts via web and Exa/SciSpace/Parallel excerpts; no theorem import from unverified PDF sections. Use inherited Polyanskiy-Wu decision distortion and Wager fixed-policy counterfactual from 123. For this frozen deterministic macro we derive a sufficient condition independent of statistical prediction; no claim of human cognition or universal optimal policy.""",
)
st(
    3,
    "Specify reachable exact certificates and readout semantics",
    """T selects at most two initially unknown visible arms by descending visits and index, goal child+1 first, child-1 second, up to64 logical queries each in16+48 slices. No shared branch budget interference since128 total; break after any root +1. Exact readout causal115: smallest index known win, otherwise all-known max(exact,n,index), otherwise max(n,index) excluding exact losses when any viable. Retain all arm identities, visits fixed. Local oracle terminal ±1 or0 at full board, E5 shallow/prove_profile only ±1 or UNKNOWN (code verified). Local depth3, child board has root occupancy+1. No draw can be proved when child occupancy+3<49; otherwise retain 0 conservatively. An unresolved depth0 never treated as draw. Define outcome set for remaining r: UNKNOWN always, root -1 if child p<=r, root+1 if child m<=r, root0 if draw possible and r>0. Already exact singleton. This is a superset of actual future certificates, not latent game values.""",
)
st(
    4,
    "Construct exact-preserving mutations",
    """W: use fixed-size65-entry work table, initialize from all current path nodes once per slice, recompute each changed leaf and ancestor only, same directed order/ties and query cap. K: after first16 if goal still feasible but both exact signs require >48 and draw impossible, omit remaining branch work, retain UNKNOWN. I: same as K plus enumerate current outcome set vs UNKNOWN for each possible future second-branch certificate; simulate early known-win termination exactly. Skip only if readout agrees for all outcomes and suffix. At most two branch candidates, suffix superset includes UNKNOWN, both signs, draw if occupancy permits. Check only at16 boundary, no unbounded expensive guard. Fixed baseline same prefix and branch order. I may differ in exact telemetry but must match final index/move/physical NN. No learned threshold, caches, or additional NN. Compare actual W/T, K/W, I/K, I/T; transfer I/T and I/X. No claim that logical query reduction means CPU reduction.""",
)
st(
    5,
    "Derive query lower bound and pointwise action-preservation lemma",
    """At a queried frontier freeze exposed unresolved leaf positions including unqueried children. Distinct path leaves form disjoint subtrees. Any exact root +1 certificate must contain a child -1 certificate; any root -1 must contain all child+1 certificates (omitted forced replies rigorously lose). Each still unqueried exposed leaf needed in such certificate consumes >=1 future logical query in its own subtree, even if later expansion helps. At known exact sign, cost0 for same sign and INF opposite; queried exhausted unresolved cannot produce a certificate. Inductively min/sum p,m lower-bound necessary extra path queries to certify each sign, despite later tree expansion. This is stronger than previous use as scheduling surrogate, only for fixed path-tree oracle and logical cost, NOT CPU or deduplicated DAG physical work. Saturation1e6 exceeds max finite exposed depth3 frontier and budget. If p>r and m>r and no draw possible, all completions remain unknown. For global readout let B fixed exact overlay of prior branches, v in superset S of current branch outputs, w in suffix set R. If current v=+1 baseline stops, otherwise apply w. Let f(v,w)=rho(B+v+I(v!=+1)w), with absent certificate identity. If for every pair f(v,w)=f(None,w), omission preserves actual baseline readout including early exit; suffix procedure independent of first branch except stop and per-branch cap. Apply backwards/inductively across skips; no guarantee of retaining all exact information in I. When output fixed, H(readout | z,future computation)=H(readout |z)=0 for invariant suffix; decision distortion relative T is0, no signed utility loss against fixed deterministic opponent if same move each state; net savings positive in logical cost, not automatically wall time. FEP-inspired cost of action-irrelevant information, IIT-inspired simultaneous suffix completions rather than independent single-feature effect, not literal Phi. W incrementally updates exact recurrence by ancestor dependency and deterministic path identity: induct on steps and selected child, unchanged siblings retain exact cached pairs. Wolfram verified min/max interval order. Preserve all alternative hypotheses and actual cost tests.""",
    [D / "math124.py"],
)
st(
    6,
    "Audit unknown and opposite-sign outcomes, draw and early-win boundaries",
    """Cannot stop merely p>r for desired goal; opposite sign may still emerge while searching. Include both signs and draw when not excluded. For queried node exact opposite sign possible even if goal fails. Check root vs child sign mapping, forced singleton, draw at full board, all-known readout, tie rule, absent suffix, early +1 skips suffix. No theorem on tree with shared physical queries or different oracle. W uses fixed-size table for at most64 queried path nodes plus initial node, per-slice initialization; old methods unchanged. I guard on subset of current possible outputs; if no skip, run exact baseline T. Conservative fallback no assumption actual future wins unavailable. Verify on actual former negative-advantage board using replay, not use as new heldout evidence.""",
)
with (D / "THEORY_CHECK124.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math124.py")], check=True, stdout=o)
st(
    7,
    "Execute exhaustive bound and readout finite checks",
    """Exhaustive abstract completion-set readout including early win; independently enumerate actual bounded reference continuations on all reachable small-game nonterminal states. Verify future exact result always in derived outcome superset including draw. No native performance inference yet.""",
    [D / "THEORY_CHECK124.json"],
)
ct = C.Counter()
sources = {}
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN123 / (split + "123.jsonl")
    sources[str(f)] = sha(f)
    for line in f.open():
        r = json.loads(line)
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        d = ((r["arms"]["T"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision117"
        )
        if not d:
            continue
        # Recover candidate moves from actual T branches, including candidates
        # not reached due to an early win: omit those rows from this diagnostic.
        ps = d["proofs"]
        cs = d["candidates"]
        if not ps or len(ps) != len(cs):
            continue
        states = [(b, a | (1 << p["move_idx"])) for p in ps]
        arms = d["base"]["arms"]
        outs = [scan(arms, cs, states, k) for k in (0, 1, 2)]
        assert (
            outs[0]["recommended"]
            == ((r["arms"]["T"]["meta"]["reinvest114"])["recommended_idx"])
        )
        assert outs[0]["queries"] == sum(p["work"]["queries"] for p in ps)
        for k, x in enumerate(outs):
            assert x["recommended"] == outs[0]["recommended"]
            ct[f"queries{k}"] += x["queries"]
            ct[f"cuts{k}"] += len(x["cuts"])
        ct["roots"] += 1
write(
    D / "HISTORICAL124.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="retrospective replay of prior T branches whose all candidate identities are recorded; omitted early-win rows; no new policy credit",
    ),
)
st(
    8,
    "Measure actual historical certificate pruning opportunity",
    """Replay prior complete T proof branches, same deterministic path and budget, test candidate query counts and final readout. Preserve actual negative-advantage witness in source hash. Treat historical data as diagnostic only, not training or independent evidence.""",
    [D / "HISTORICAL124.json"],
)
st(
    9,
    "Specify native and experimental contract",
    """Use bit31+bit28+bit30 for new mode30-32? Instead explicit bit31+bit30 subcode0,1,2 =>32..34; no overlap with prior modes. New dedicated prove124 runs same T loop, fixed array work table; receipt cuts with before, possible masks, suffix and reason. Independent Python oracle path replay and readout pair, exact T/W/K certificate equality, T/I action/NN parity. Actual fresh24+24 reached roots, source baseline suffix parity;16 paired core,8 transfer; deterministic full game parity of optimized T vs T mirror compared across matched family. No new evaluator fit. Record physical CPU and total time separately.""",
)
st(
    10,
    "Close theory and hand off exact bounded code",
    """R1-R10 complete, direct lower-bound proof and finite checks preserved. C1-C10 actual implementation, fixed test, actual game and timing, per-stage weight and publication. No automatic Origin125.""",
)
