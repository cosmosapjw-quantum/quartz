from checkpoint119 import *
from math119 import *
import math

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin118-polarity-20261202"
    ).split()[0]
    == BASE
)
s = read(P118 / "SOURCE118.json")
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
    P118 / "REPORT118.json",
    P118 / "AUDIT118.json",
    P118 / "MATHHARNESS118.json",
    P118 / "PLAN118.json",
    P118 / "HISTORICAL_CORRECTED118.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN118 / "mcts_demo118",
    P110 / "MATHHARNESS110.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE119.json", src)
w = read(P118 / "MATHHARNESS118.json")
p = w["seq118_proposal"]["masses"]
w["seq119_proposal"] = dict(
    masses={
        "P": p["P"],
        "X": p["X"],
        "G": p["B"],
        "D": p["X"],
        "J": math.sqrt(p["V"] * p["R"]),
    },
    evidence_ids=[],
    scope="inherited prior; G sign-agnostic, D same-frontier fixed mixed, J incumbent-directed shared budget; no global bank change",
)
write(D / "MATHHARNESS119.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock Origin118 and choose persistent interval proof controller",
    """P2 scoped EXIT1 result frozen. Origin118 X exploratory .531 vs B, V proof kernel faster but no full CPU improvement. This cycle isolates shared proof representation and polarity, retains incomplete proof state across action switches. Strong P/X, G sign-agnostic, D same kernel mixed, J shared budget incumbent-first. Same B5 and exact readout. Native subagent NOT_RUN, serial fallback. No new evaluator training; two frozen scratch regimes transfer only.""",
    [D / "SOURCE119.json", D / "checkpoint119.py", D / "theory119.py"],
)
st(
    2,
    "Ground persistent proofs and decision-relevant root intervals",
    """Kishimoto/Winands/Muller/Saito, Game-Tree Search Using Proof Numbers: The First Twenty Years (2012), DOI 10.3233/ICG-2012-35302, survey of proof/disproof and df-pn; van den Herik/Winands Proof-Number Search and its Variants (2008), section 2.5 depth-first variant; https://dke.maastrichtuniversity.nl/m.winands/documents/pnchapter.pdf. Lambda Depth-First Proof Number Search IJCAI2007 https://ijcai.org/proceedings/2007/387 describes thresholds and reuse. Kaufmann/Koolen NeurIPS2017 https://proceedings.neurips.cc/paper_files/paper/2017/hash/a6d259bfbfa2062843ef543e21d7ec8e-Abstract.html root confidence intervals, not our deterministic exact bounds. Randall et al EWS IJCAI2024 https://ijcai.org/proceedings/2024/774 expected proof work. Read primary abstracts/excerpts via web/Exa/SciSpace/Parallel; use principles, not claim reproduction or theorem transfer. Unlike PNS no proof-number best-first and no cross-path TT. Exact monotonicity derived independently.""",
)
st(
    3,
    "Define retained node identity and exact interval state",
    """Free Gomoku7 k4, side-to-move a,b disjoint, remaining depth d<=3. Store every queried path node with board, incremental class, [l,u] in ternary [-1,0,1], sorted eligible moves and queried children. E5 terminal oracle once per path node. Unknown [-1,1], exact [v,v]. Forced singleton reply reduction from Origin118 exact. Unqueried child contributes [-1,1]; depth0 unresolved remains unknown, not terminal draw. At most one new query per step; no repeated oracle along same path across slices. Board transpositions via distinct paths are not merged. DFS scan immediate child list before descending unknown children, same ordering/depth as 118. Goal=0 both signs, goal +/-1 skip nodes excluding target, recurse with negated goal. Preserve exact evidence of opposite sign. No full-solver completeness claim under bounded depth.""",
)
st(
    4,
    "Construct matched frontier and incumbent-directed scheduling mutations",
    """P prefix16, X old mixed two 64-query goal calls, G retained frontier both signs each top2 cap64, D same frontier fixed goal child+1 first, child-1 second cap64 each. G/D identical candidate order, depth, oracle, representation and budget; differing goal masks. J choose actual exact-aware incumbent if visible unknown, then next unknown by visits, first incumbent refutation and challenger verification, alternate 16-query slices, switch exhausted/excluded target to sign-agnostic continuation without resetting tree, common128 budget, stop on any exact root win. J may redistribute per-arm cap so compare whole allocation policy vs D, not pure resume speed. All use same 16 prefix and exact-only overlay, no extra NN. Predeclared two opponents, own B5V16, opponent B5V16 or A1V16, price NN1/128, proof query1/4096 plus separate actual CPU. No model fit. Keep earlier KG/Bellman work as future action-selection prior rather than add arbitrary learned threshold.""",
)
st(
    5,
    "Derive interval monotonicity, resume composition and decision regret bound",
    """For each queried node, V=max_i -V_i. Given valid child intervals [l_i,u_i], parent L=max_i(-u_i), U=max_i(-l_i). Tightening each child interval raises L and lowers U, so L<=V<=U inductively. Unqueried child [-1,1] included; forced singleton valid by prior theorem. If interval collapses, exact. For goal g not in [L,U], no completion of retained evidence can achieve target; skipping that subtree for that goal cannot miss a witness. A later opposite goal may still use its existing evidence. Partial bounds never passed as exact terminal backup. For actual chosen arm a, robust simple regret bound r(a)=max(0,max_{j!=a} U_j-L_a). For any valid completion, max_j V_j-V_a<=r(a); max over independent completions attains bound. If U_i<max_j L_j, arm i cannot be optimal. Nonzero interval width alone is not decision value. Root policy J operationalizes incumbent refutation and challenger verification; it does not yet solve optimal Bellman acquisition. For deterministic frontier step F_g, repeated call with identical goal and cap increments satisfies F_g^(b+c)=F_g^c F_g^b, including absorbing exhausted states; proof by deterministic state identity. A restarted phase buys the same prefix again, while retained state does not; allocation count savings not CPU guarantee. Goal switch is not commutative, but preserves interval monotonicity. Conditional entropy of exact known value zero; retained partial bounds are information, not calibrated probabilities. FEP risk+cost and IIT-inspired jointly constraining action intervals motivate separate metacontrol, no literal biology. Gibbs prior masses updated from actual evidence, not runtime thermodynamic claim. Wolfram checked max-negation monotonicity under ordered endpoints.""",
    [D / "math119.py"],
)
st(
    6,
    "Audit bounded path, resource and cross-goal semantics",
    """Require root legal nonterminal and sound E5. At each query preserve mover sign and all eligible children, omitted replies proven losses. Check cap before query; prefix invariance under slicing with fixed goal. No cross-goal proof of negative from failure; only bound exclusion. Goal mask cannot remove true target, but may miss proofs under finite budget. Actual state/action aliases and two opponents averaged within root, not independent duplicate. Exact readout may differ on minimax-equivalent choices vs weak opponent. Compare physical CPU, not window count as cycles. Native policy and Python independent reference use same rules; validate actual query counts and interval per slice. J actual incumbent may be exact/nonvisible; fall back to visible unknown challenger. No production change.""",
)
subprocess.run(
    [sys.executable, str(D / "math119.py")],
    check=True,
    stdout=(D / "THEORY_CHECK119.json").open("w"),
)
st(
    7,
    "Execute exact finite interval and resume checks",
    """Exhaustive reachable 3x3 state reference, all three goal choices and budgets1/8/16/64, compare segmented and one-shot actual query traces, interval containment against complete minimax; switch goals and check monotonicity. Counts in THEORY_CHECK119.json, independent Python reference. Native parity follows C.""",
    [D / "THEORY_CHECK119.json"],
)
ct = C.Counter()
sources = {}
seen = set()
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN118 / (split + "118.jsonl")
    sources[str(f)] = sha(f)
    for line in f.open():
        r = json.loads(line)
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        d = ((r["arms"]["X"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision117"
        )
        for p0 in (d or {}).get("proofs", []):
            m = p0["move_idx"]
            key = (a, b, m)
            if key in seen:
                continue
            seen.add(key)
            g = p0["goal118"]
            x = Frontier(b, a | 1 << m)
            y = Frontier(b, a | 1 << m)
            u = x.run(0, 64)
            v = y.run(g, 16)
            q = y.queries
            z = y.run(-g, 48)
            ct.update(
                branches=1,
                old_cert=int(p0["value"] is not None),
                agnostic_cert=int(u[0] == u[1]),
                switch_cert=int(z[0] == z[1]),
                agnostic_queries=x.queries,
                switch_queries=y.queries,
                retained_prefix=q,
                tightened=int(z != (-1, 1)),
            )
write(
    D / "HISTORICAL119.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="valid Origin118 X branch states, retrospective exact interval and switch headroom; not policy benefit",
    ),
)
st(
    8,
    "Measure retained proof opportunity on actual previous branches",
    """Run sign-agnostic64 and fixed 16/48 sign switch on real prior X branches; preserve exact certificates, intervals and actual paid counts. Retained prefix counts not claimed as total saved work unless same target restart. No previous test as new training credit.""",
    [D / "HISTORICAL119.json"],
)
st(
    9,
    "Map interval frontier into native metacontroller",
    """Reuse adaptive117 decision and exact overlay, new combination flags on bit30 with unused combinations 25+27 G,25+28 D,27+28 J; previous flags remain. Native tree inside proof111 uses incremental classes and per-path Vec, bounded <=128 queries. Branch receipt interval and slices (goal, paid, interval after), root actual incumbent and candidates. J shared budget and masked next computation. G/D same kernel and candidate order. Independent Python scheduler reference, actual native RED/GREEN, paired terminal and arena, scratch transfer. No global TT mutation or learned policy fit.""",
)
st(
    10,
    "Close theory and hand off actual bounded execution",
    """R1–R10 scoped complete. C1–C10 implement and verify actual retained frontier and root allocation, fresh panels and publication. No native agents, GPU or strong N1 generality. No automatic Origin120.""",
)
