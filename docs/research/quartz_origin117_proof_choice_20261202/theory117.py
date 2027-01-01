from checkpoint117 import *
import math, random, collections as C
from math117 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin116-adaptive-20261202"
    ).split()[0]
    == BASE
)
src0 = read(P116 / "SOURCE116.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
)
for p, h in src0["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in [
    P116 / "REPORT116.json",
    P116 / "MATHHARNESS116.json",
    P116 / "PLAN116.json",
    P116 / "GATELOCK116.json",
    P116 / "AUDIT116.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN116 / "mcts_demo116",
    P113 / "MATHHARNESS113.json",
    P110 / "MATHHARNESS110.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE117.json", src)
w = read(P116 / "MATHHARNESS116.json")
p = w["seq116_proposal"]["masses"]
k = read(P113 / "MATHHARNESS113.json")["seq113_proposal"]["masses"]
# Prevent exponential historical mass from exhausting exploration; compress
# positive proposal odds by square root, preserve all original vectors.
raw = {
    "P": p["P"],
    "C": p["C"],
    "F": p["F"],
    "B": k["B5"] * p["R"] ** 0.5,
    "A": p["A"],
    "R": p["R"],
}
w["seq117_proposal"] = dict(
    masses={a: math.sqrt(v) for a, v in raw.items()},
    raw_prior=raw,
    evidence_ids=[],
    scope="tempered inherited proposal odds; R exact readout preserved as common component, not a competing runtime arm; no global bank change",
)
write(D / "MATHHARNESS117.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock Origin116 and expand computation action space",
    """Origin116 A actual decision F twice but no feasible focus; independent utility A .07747 < P .15658, R/U score .78125. P2 native historic scoped result untouched. New branch-local exact proof B, same B5 and exact readout. Correct mask for F, optional proof vs STOP/NN continuation; train on actual paired utility, two distinct fixed opponents. Full R/C tracks bounded. Native subagent NOT_RUN, serial fallback. No N1 retraining or GPU in this cycle.""",
    [D / "SOURCE117.json", D / "checkpoint117.py", D / "theory117.py"],
)
st(
    2,
    "Connect proof propagation and computation selection literature",
    """Baier/Winands MCTS-minimax hybrids (2013 DOI 10.1109/CIG.2013.6633630; 2015 journal author manuscript https://dke.maastrichtuniversity.nl/m.winands/documents/paper%2049.pdf), backpropagation section uses shallow minimax to find proven losses, distinguishes exact from rollout estimates. PN-MCTS (Doe/Kowalski/Winands 2024, https://scispace.com/papers/proof-number-based-monte-carlo-tree-search-4nfqys3dk7) integrates proof/disproof numbers into selection/readout/solving; we use bounded exact interval endpoints, not proof-number optimization. Randall et al Expected Work Search IJCAI2024 https://ijcai.org/proceedings/2024/0774.pdf motivates combining proof work and win rate, no theorem transfer. Callaway et al UAI2018 https://proceedings.mlr.press/r16/callaway18a.html section 2: metalevel action value balances decision and cost, not pure information. Primary abstracts/excerpts obtained using web/Exa/Parallel/SciSpace; no priority claim or full theorem extraction. Existing E5 proof and Origin116 actual causal evidence supply project-specific construction.""",
)
st(
    3,
    "Define exact bounded branch proof and explicit resource prices",
    """Domain unrestricted Gomoku7 k4, monotone nonterminal board, fixed current mover masks. Terminal oracle checks win/loss/draw before existing E5 sparse proof. B probes at most two unresolved root arms ordered by visit count, same last-index tie as exact readout, each at most64 E5/terminal queries, depth2 beyond leaf. Scan all legal replies at depth1, if unresolved at depth2 explore unknown replies with remaining budget. At any node one child -1 proves +1, all children exact prove max negation; otherwise UNKNOWN (no pseudo-loss). Store sound root-local exact overlay only, no TT mutation/backups or NN calls. B stops after proof, if unknown preserve exact readout. F only available when visible unknown focus with positive KG2, otherwise explicit alias CONTINUE for fixed F; adaptive masks F. A at t16 selects P/C/F/B among available. Same fixed visit contracts16/32. Root proof budget measured separately: queries <=128, actual profile/delta work and elapsed ns; no hard CPU claim. Tail two policies (own B5V NN16, opponent B5V NN16 or A1V NN16), same EXIT1. Paired terminal U=Y-own NN/128-proof_queries/4096; latter explicit experimental price (32 queries per NN equivalent), not CPU measurement; report zero proof-price sensitivity and actual CPU. Average two opponents within root for learning, never independent evidence count.""",
)
st(
    4,
    "Construct feasible acquisition variants and frozen utility fit",
    """P stop16, C continue32, F focused 2 visits then continue32 if feasible, B branch-local proof and stop16 (cap32 for common resident path), A learns action value. Feature vector Origin116 seven plus feasibility indicators F/B, no future proof result. Ridge separate C/F/B deltas vs P, fit F/B only on feasible dev states, intercept .25 slope2, mask before argmax, tie STOP then C then F then B. Constant/resource/joint compare on actual paired labels, not optimize test. Temper prior masses by sqrt to prevent R's 20x recent multiplication from dominating; preserve historical raw masses. All variants tested, no outcome-derived selection.""",
)
st(
    5,
    "Derive sound interval calculus, action mask and multi-opponent utility",
    """For finite deterministic zero-sum game, child V_j in [l_j,u_j]. V=max_j -V_j gives L=max_j(-u_j), U=max_j(-l_j), so L<=V<=U. Unknown [-1,1], exact [v,v]. An exact child -1 yields L=U=1; if all children exact, L=U=max(-v_j). Incomplete scan may never infer loss/draw from inspected subset; uninspected child contributes [-1,1]. Additional recursive expansion preserves validity by induction on depth; any exhausted budget returns UNKNOWN, not draw. Terminal check precedes E5 because completed windows need explicit handling. Root overlay v_a=-V(child) and exact readout respect known wins and weakly dominated losses; it changes decision but not estimator samples. Wolfram verified interval negation under bounds, exact independent finite enumeration follows.
A feasible decision set C(z) includes STOP always, F only if actual focus exists, B only if unresolved visible arm exists. With exact masked oracle marginal values d_c(z), max_{c in C(z)} d_c>=0. Uniform estimate error eps on available actions implies regret<=2eps; masking unavailable aliases prevents credit to nonexistent information channel. If unavailable F maps to C, their true conditional utility is identical, different learned coefficients are estimation artefact. Define U_{c,o}=Y_{c,o}-(Nroot+Ntail_own)/128-Qproof/4096, average across two fixed opponents o per state. Same action alias identity: delta U=-delta root rows/128-delta proof queries/4096 plus tail term only if action differs. This estimates conditional utility under finite mixture of tail policies, not adversarial minimax or independent games. Root budget price is declared not fitted. FEP-inspired information risk/energetic price, IIT-inspired complementary exact/NN evidence; no literal Phi or biological free energy. Conditional minimax interval width decreases only with certified evidence; uncertainty reduction need not increase actual payoff against imperfect opponents. Gibbs entropy-regularized proposal selection with prior mass m and credit exponent: p_new proportional m exp(eta gain), tempering p proportional sqrt(m) reduces concentration, not a physical thermal system.""",
    [D / "math117.py"],
)
st(
    6,
    "Check unknown, terminal, cap, masking and provenance boundaries",
    """No proof from partial AND condition; all uninspected children treated unknown. Terminal win sign from side to move, full board draw, all legal moves evaluated when asserting exact loss/draw. Root overlay indexed by stable resident edge index, exact known values never overwritten. B no additional NN or visits, proof work bounded by query cap not CPU. F fixed alias explicit C when no focus; A action mask. Same prefix across policies, two opponents identical action reuse per opponent, no cross-opponent alias; no double counting or equal CPU assertion. Source identity and old baseline preserved. Verify actual code against independent Python proof and replay.""",
)
subprocess.run(
    [sys.executable, str(D / "math117.py")],
    check=True,
    stdout=(D / "THEORY_CHECK117.json").open("w"),
)
st(
    7,
    "Execute finite minimax, interval and action mask verification",
    """Actual exhaustive reachable small game minimax check with four caps; sample 100 reachable 7x7 states, compare original exact E5 where defined; exact finite interval completions and feasible argmax cases. Counts and assertions in THEORY_CHECK117.json; proof soundness supported by derivation, not strength. Native Rust parity required later.""",
    [D / "THEORY_CHECK117.json"],
)
ct = C.Counter()
sources = {}
for s in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN116 / (s + "116.jsonl")
    sources[str(f)] = sha(f)
    for l in f.open():
        r = json.loads(l)
        d = ((r["arms"]["P"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision116"
        )
        if not d:
            continue
        ct["roots"] += 1
        ct["focus_available"] += d["focus"] is not None
        if "A" in r["arms"]:
            z = ((r["arms"]["A"].get("meta") or {}).get("reinvest114") or {}).get(
                "decision116"
            )
            if z and z["action"] == 2:
                ct["A_focus"] += 1
                ct["A_unavailable"] += z["focus"] is None
        # Assess proof headroom on actual chosen prefix board, not new strength.
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        m = r["arms"]["P"]["best"]
        old = (
            dec(b, a | (1 << m), 7, 4, 49)[0]
            if terminal(b, a | (1 << m), 7, 4) is None
            else terminal(b, a | (1 << m), 7, 4)
        )
        if old is None:
            v, c = probe(b, a | (1 << m))
            ct["prior_unknown"] += 1
            ct["queries"] += c
            ct["new_cert"] += v is not None
            ct["new_refutations"] += v == 1
write(
    D / "HISTORICAL117.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="prior actual chosen root actions, retrospective proof headroom not policy benefit",
    ),
)
st(
    8,
    "Measure actual prior feasibility defect and branch-proof opportunity",
    """Re-read prior actual prefix/heldout snapshots, count available focus and A unavailable choices; run independent bounded proof on prior unknown chosen branches for diagnostic headroom only. No reuse as final test or training target. Retain proof B as explicit new action even if few opportunities. Weights tempered only as exploration prior, new evidence credit in C.""",
    [D / "HISTORICAL117.json"],
)
st(
    9,
    "Bind root proof and masked action to native engine",
    """Add marker bit29, reuse low mode bits25/27/28 for B/F/A (no bit24). Existing F1 policy115 + B5 retained. At t16 actual snapshot and mask, P/C/F/B/A decision, B proof at most two visible unknown arms, exact root overlay, no TT mutation; return final recommendation and receipt with move ids, queries/certs/work. F unavailable aliases C explicitly; A excludes. New Rust module and generated weights, prefit/final native builds. Paired two opponent tails, independent development and test, actual paired arena A/P,A/B,A/C,B/P and F/C. Validate native output and independent proof reference. Preserve frozen P2 and prior branches.""",
)
st(
    10,
    "Close scoped theory and hand off actual code and tests",
    """R1-R10 completed scoped. C1-C10 implement and evaluate actual native masked proof controller, conditional utility and multiple tails. CPU serial; no N1 training, no equal realized CPU guarantee or population inference, no native subagent. Do not start Origin118 automatically.""",
)
