from checkpoint118 import *
from math118 import *
import math

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin117-proof-choice-20261202",
    ).split()[0]
    == BASE
)
prev = read(P117 / "SOURCE117.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
)
for p, h in prev["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in [
    P117 / "REPORT117.json",
    P117 / "AUDIT117.json",
    P117 / "MATHHARNESS117.json",
    P117 / "PLAN117.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN117 / "mcts_demo117",
    P113 / "MATHHARNESS113.json",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE118.json", src)
w = read(P117 / "MATHHARNESS117.json")
p = w["seq117_proposal"]["masses"]
raw = {"P": p["P"], "B": p["B"], "V": p["B"], "R": p["B"] * 0.5, "X": p["B"] * 0.75}
w["seq118_proposal"] = dict(
    masses={a: math.sqrt(v) for a, v in raw.items()},
    raw_prior=raw,
    evidence_ids=[],
    scope="tempered per-operator proposal mass, old exact-readout and failed adaptive evidence retained",
)
write(D / "MATHHARNESS118.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock Origin117; isolate proof polarity at equal NN prefix",
    """P2 historical scoped result frozen; B117 showed 29 exact win receipts, no losses, weak independent common-tail gain, positive small arena. Origin118 splits targeted VERIFY/REFUTE with same B5 root and E5 leaf backend. P/B strong controls, V/R/X native; no new model training, two frozen scratch evaluator transfer regimes. Native subagent NOT_RUN, serial fallback. Compare same proof query upper bounds and actual CPU, not equal realized time.""",
    [D / "SOURCE118.json", D / "checkpoint118.py", D / "theory118.py"],
)
st(
    2,
    "Read AND/OR proof and expected-work literature",
    """Randall et al Expected Work Search IJCAI2024 DOI 10.24963/ijcai.2024/774, section 3.1 eqs (1),(2): sum costs at loss nodes, reach-weighted sum at win nodes. https://arxiv.org/abs/2405.05594 ; Allis proof-number and df-pn summarized in Lambda Depth-First Proof Number Search (IJCAI2007) https://ijcai.org/proceedings/2007/387 section 3.2. Allis Searching for Solutions in Games and AI chapter5 threat-space and proof-number search: https://cris.maastrichtuniversity.nl/ws/files/588458/guid-36b5cf0a-cf06-4602-afdb-1af04d65c23b-ASSET1.0.pdf. Primary excerpts via web/Exa/Parallel and SciSpace. Our bounded goal predicate differs from PNS (no proof-number best-first or completeness guarantee); tactical ordering is a proxy, not EWS calibrated work. Prior exact window sharing from Origin113 used directly. Source-dependent optimality not claimed.""",
)
st(
    3,
    "Fix target propositions and budget",
    """Unrestricted 7x7 k4, ordered mover masks, terminal and exact E5 leaf oracle. Goal +1 is exists child goal -1; goal -1 is every legal child goal +1. Return exact requested sign only, otherwise UNKNOWN. A failed proof is never opposite proof. Depth3 beyond initial oracle, <=64 queries per candidate, <=128 per root. Scan leaf values of all eligible moves before recursively expanding unknowns, retain initial result rather than query again. Forced unique opponent immediate threat reduces eligible moves to singleton; own immediate win or multiple opponent threats already handled by E5. Order by number of own unblocked two-empty windows containing move then three-empty windows, descending; ties ascending move. No probability or calibrated work claim. Incremental parent classes carry exact color swap; root classification once per branch, terminal class j0, materialize active E5 windows. Explicit counters for queries, forced skips, materialization and delta/triples; CPU actual.""",
)
st(
    4,
    "Construct polarity mutations and matched controls",
    """Same 16 resident visits, same root candidates top2 visible unknown by visits last-index tie. P stops, B old complete local depth2/cap64, V target child loss for each, R target child win for each, X refute first candidate and verify second (if only one refute only), no additional NN/visits. X is fixed structural action selection, not learned gate. Each branch <=64; stop after verified root win. All sign-targeted variants share depth3 and same backend; B depth/order differs so comparative effect is whole kernel not polarity alone. Use same two fixed tail opponent regimes as valid Origin117 and two prior frozen scratch evaluators for exploratory transfer; no new threshold tuning.""",
)
st(
    5,
    "Derive forced-reply contraction and asymmetric proof-work ordering",
    """Let W_X(s) be distinct legal immediate winning moves. In nonterminal s with W_A empty and W_B={r}, every move m!=r leaves r legal and winning for B, so V(s_m)=+1 from B's perspective. Then V(s)=max(-1,-V(s_r))=-V(s_r). If W_B has >=2 distinct moves, all moves lose; if W_A nonempty, own immediate win takes precedence. Thus existential and universal proof obligations contract exactly to singleton, without assuming opponent plays optimally in empirical payoff. At unresolved leaf after E5 only zero or one opponent threat remains. OR success requires any proven child -1; AND success requires every eligible child +1; skipped nonblocking replies are proven child wins. Partial budget/depth failure yields UNKNOWN. Induction on remaining depth proves no false certificates. Store previously queried unknown and expand directly, no duplicate oracle call for that state within same path. Exact class update from Origin113 retains window provenance and opponent/own swap; terminal j0 is exact.
Independent fixed-probability OR tests: E cost i then j = c_i+(1-p_i)c_j; difference vs reverse p_j c_i-p_i c_j. Thus descending p/c minimizes expected cost by adjacent swaps under independent outcomes and fixed positive costs. AND early failure uses (1-p)/c; completion requires all successful. Real game trees correlated, tactical window count is only heuristic ranking, not calibrated p. Wolfram verified pairwise identity.
For exact certificate target H, conditional entropy H(V_i|z)=0 only when known; proof success reduces interval width 2 to0 but failure UNKNOWN may reveal search limits, not a value bound. Separate VERIFY and REFUTE as different epistemic actions in metalevel MDP. FEP-inspired cost/risk and IIT-inspired complementary branch evidence are operational hypotheses, no literal biology. Gibbs tempered proposal mass preserves exploration; no global bank change. Decision value measured using actual paired tails, not certificate count.""",
    [D / "math118.py"],
)
st(
    6,
    "Audit sign, terminal, budget and ordering boundaries",
    """Goal -1 cannot be concluded from only a subset except exact forced-reply contraction (all excluded replies rigorously lose); draw not a win/loss. Goal+1 must have proven losing child. At depth0 use only oracle. Previously unknown children reused without second oracle call; query cap prechecked, skip counter not CPU cycles. Classes terminal j0 and full board draw precede proof profile. No TT mutation, exact overlay only. Directional query can miss opposite true sign; not a complete exact solver. D4 identity and same state/action tail aliases; explicit turn parity every tail move, preserve invalid history excluded. X structural not optimal; use matched V/R. NN prefix parity tested. Scratch evaluator transfer not independent strong training.""",
)
subprocess.run(
    [sys.executable, str(D / "math118.py")],
    check=True,
    stdout=(D / "THEORY_CHECK118.json").open("w"),
)
st(
    7,
    "Execute small-game exact proof and work-order checks",
    """Actual all reachable 3x3 nonterminal states both goal signs and four caps, independent minimax reference; 150 sampled 7x7 polarity consistency and exact E5 values, finite rational cost-order identity. Counts recorded, no 7x7 completeness claim.""",
    [D / "THEORY_CHECK118.json"],
)
from collections import Counter

ct = Counter()
sources = {}
seen = set()
for split in ("CAUSALDEV", "CAUSALTEST"):
    f = RUN117 / (split + "117.jsonl")
    sources[str(f)] = sha(f)
    for l in f.open():
        r = json.loads(l)
        a = sum(1 << i for i in r["opening"]["moves"][::2])
        b = sum(1 << i for i in r["opening"]["moves"][1::2])
        d = ((r["arms"]["B"].get("meta") or {}).get("reinvest114") or {}).get(
            "decision117"
        )
        for z in (d or {}).get("proofs", []):
            m = z["move_idx"]
            key = (a, b, m)
            if key in seen:
                continue
            seen.add(key)
            ct["branches"] += 1
            ct["old_cert"] += z["value"] is not None
            for g in (-1, 1):
                v, c = solve_goal(b, a | (1 << m), g)
                ct["verify" if g == -1 else "refute"] += v is not None
                ct["verify_queries" if g == -1 else "refute_queries"] += c.get(
                    "queries", 0
                )
                ct["forced_skips"] += c.get("forced_skips", 0)
write(
    D / "HISTORICAL118.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="valid prior branch identities only; retrospective proof headroom, not strength",
    ),
)
st(
    8,
    "Compare polarity-specific work on real prior branch receipts",
    """Recompute valid Origin117 B branch positions with both exact goals; exclude invalid-alternation raw records. Count actual old/new sign coverage and query costs. Use as hypothesis evidence only, no new training credit. Native experiments on fresh root banks, no automatic promotion.""",
    [D / "HISTORICAL118.json"],
)
st(
    9,
    "Translate to native exact kernel and metacontroller",
    """Add opt-in bit30 and sign mode bits25/27 on existing F1+B5. At16 use same candidate order as B117; proof action chooses goal sign(s); reuse existing receipt/overlay through separate policy118 decision or extension, record each branch requested goal and actual cost. Native shared class and terminal checks in proof111.rs. Independent reference and actual parity; P/B unchanged. Actual two-opponent paired roots and separate same-evaluator arena, exploratory prior scratch evaluator transfer. No CPU cap claim.""",
)
st(
    10,
    "Close theory and hand off actual scoped execution",
    """R1–R10 scoped complete; C1–C10 implement, build, test and actual paired evidence, publish each stage and verify backups. No native agents, GPU or strong N1 training; no automatic Origin119.""",
)
