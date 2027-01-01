from checkpoint113 import *
import random, collections as C
from sibling113 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin112-incremental-20261202",
    ).split()[0]
    == BASE
)
s = read(P112 / "SOURCE112.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    origin111=git("rev-parse", "research/quartz-origin111-proof-20261202"),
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
    P112 / "REPORT112.json",
    P112 / "MATHHARNESS112.json",
    P112 / "PLAN112.json",
    P112 / "TRAINLOCK112.json",
    P112 / "THEORY_CHECK112.json",
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN112 / "mcts_demo112",
]:
    src["inputs"][str(f)] = sha(f)
assert (
    src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
    == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
)
write(D / "SOURCE113.json", src)
w = read(P112 / "MATHHARNESS112.json")
p = w["seq112_proposal"]["masses"]
b = w["bank"]
w["seq113_proposal"] = dict(
    masses={
        "S5": p["D5"],
        "B5": p["E5"],
        "T5": (p["D5"] + p["E5"]) / 2 * b["INTERACTION"] / 1024,
        "E5": p["E5"],
        "M5": p["M5"],
        "F3": p["F3"],
        "R5": p["R5"],
    },
    evidence_ids=[],
    scope="component mutations, proposal mass not posterior; old regimes kept separate",
)
write(D / "MATHHARNESS113.json", w)


def stage(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


stage(
    1,
    "Lock Origin112 and exact shared-proof economics",
    """Question: factor deterministic information common to sibling proof computations, retaining E5 certificate map, no changes to P2 or root selection. Origin112 exact delta reduced full scans 41.63% but ~4% CPU; R5 low hit rate, CPU overhead. New S5 sparse delta, B5 sibling-shared classification, T5 combination; E5/M5/F3 controls. No cache promotion. Actual native same-root identity, prospective paired CPU experiment, larger matched teacher training pilot with independent seeds; not new P2 confirmation. Native agents unavailable, serial fallback.""",
    [D / "SOURCE113.json", D / "checkpoint113.py", D / "theory113.py"],
)
stage(
    2,
    "Ground shared work and metareasoning in primary sources",
    """Allis et al. threat-space search 1993 (https://aaai.org/papers/0001-fs93-02-001-go-moku-solved-by-new-search-techniques), exact game-specific threats; Czajka's original engine account https://sortingsearching.com/2020/05/18/gomoku.html describes neighborhood threat updates, not peer-reviewed theorem. Randall et al. Expected Work Search (IJCAI 2024) https://ijcai.org/proceedings/2024/0774.pdf; PN-MCTS https://doi.org/10.1109/TG.2024.3403750 use proof size/selection, not our exact operator. Horvitz & Breese Ideal Partition of Resources for Metareasoning (1990 report, https://arxiv.org/abs/2110.09624) motivates minimizing metalevel overhead. Exa/SciSpace/Parallel retrieved primary excerpts and original technical account; no novelty or theorem transfer. Origin112 actual cost evidence motivates replacing whole-state cache with deterministic sibling sharing.""",
)
stage(
    3,
    "Define exact color-swapped window classification and work",
    """Unrestricted 7x7 k4 monotone placement, A current mover B opponent, disjoint masks. Windows indexed 0..87, I_m incidence bitset of windows containing m. C_X,j set of unblocked windows with exactly j empties, j=0..4; all-empty belongs to both colors. Child mover B; classify before each expansion batch, not persistent game cache. Only nonterminal children use proofs, unsupported game falls back. Exact E5 uses full forcing family (not full minimax). Work counters distinguish shared parent full scans, enumerated active child windows, continuation incidence scans and NN calls; no claim equal cost per unit.""",
)
rng = random.Random(11320261202)
m = w["seq113_proposal"]["masses"].copy()
order = []
while m:
    x = rng.choices(list(m), weights=list(m.values()))[0]
    order.append(x)
    del m[x]
write(
    D / "MUTATIONS113.json",
    dict(
        order=order,
        seed=11320261202,
        variants={
            "S5": "direct full profile plus sparse continuation",
            "B5": "shared class plus old delta",
            "T5": "shared class plus sparse continuation",
            "E5": "full-profile exact delta",
            "M5": "prior screened control",
            "F3": "shallower strong control",
            "R5": "prior low-hit cache control",
        },
    ),
)
stage(
    4,
    "Construct independent component ablations and combined policy",
    """S5 reduces triple iteration to incidence set of candidate m and restricts residual fork checks to vertices with original degree>=2. B5 factors classification across sibling batch without sparse delta. T5 both. All use same E5 candidate order and uncapped exact checks, so no additional strength claim by design. Exact sign and mode isolation. Weighted mutation order selects exploration order; all three feasible variants tested, not choosing from outcomes.""",
    [D / "MUTATIONS113.json"],
)
stage(
    5,
    "Derive exact set algebra, work bounds and zero-information sharing",
    """# Exact sibling calculus
Given parent A/B ordered mover masks, after legal m by A child mover B. For every empty-count j, C'_B,j=C_B,j minus I_m, because m blocks every previously B-unblocked incident window. C'_A,j=(C_A,j minus I_m) union (C_A,j+1 intersect I_m), with C_A,5=empty. Proof partition window into incident/nonincident; incident previously unblocked for A retains validity and reduces empty count by one. This formula preserves all window multiplicities, unlike subtracting a deduplicated edge directly. Child empty E'=E minus m; materialize W'_X from C'_X,1, pair edges from C'_X,2, own triples C'_B,3, using OR dedup. Thus entire E5 input profile is exact including perspective. Child terminal bypass existing check; no unsupported rule generalization.
Sparse delta: for eligible single forcing pair m,r, old degree<2 cannot become >=2 by vertex deletion; residual test only original fork vertices intersect admissible set. Added edges from triple windows containing m and not r; precomputed I_m selects exactly these from own triple-window IDs. Check distinct bit-neighbors with same OR union. Same lexical order and exact predicate imply S5=B5=T5=E5 on valid nonterminal child, including deterministic UNKNOWN. Finite budget semantics unchanged. Parent class needs one scan Nw; child mask algebra fixed number of machine words for 88 windows. Actual enumerations K_m=|C'_A,1|+|C'_A,2|+|C'_B,1|+|C'_B,2|+|C'_B,3|; classification materialization work proxy Nw+sum K_m vs L*Nw. Not generally Nw+sum degree only: materializing active windows costs K_m. 88 windows, total incidence 352, Wolfram arithmetic 88/352; inequality Nw+sum K_m < L*Nw iff sum K_m<(L-1)Nw. No unconditional CPU speed bound.
Information: repeated full profiles are deterministic given parent and child action. H(C_child|C_parent,m)=0, conditional shared structure allows exact reconstruction; no information added by repeating classification. For n sibling states common deterministic parent class once, cost functional C_share=C_parent+sum C_materialize, choose shared route iff lower cost for same result. Working-memory/FEP analogy: minimize redundant sensory/computational work with preserved sufficient state, no literal biological FEP. Joint threat constraints remain exact, not IIT Phi. Statistical physics: sparse incidence factorization is local interaction hypergraph, Gibbs proposal weights for algorithm exploration, not equilibrium dynamics. Origin110 optional acquisition remains unresolved for proof-vs-NN decision; this cycle optimizes cost at identical information.
""",
    [D / "sibling113.py"],
)
stage(
    6,
    "Check color swaps, empty windows, duplicate edges and proof domain",
    """Adversarial conditions: empty windows belong to both colors and shift only attacker; blocked windows cannot become unblocked in monotone placement. Derivation preserves distinct neighbor identity even when duplicate windows generate same pair. Count j=0 retained but terminal handled upstream. Child moves valid via existing candidates, no mutation of parent profile. Parallel batches local immutable class; no shared mutable cache. Sparse residual test cannot discard newly created fork because new triple edges separately added. Child class exactness does not prove game strength; compare same-root full receipts and paired arena.""",
)
subprocess.run(
    [sys.executable, str(D / "sibling113.py")],
    check=True,
    stdout=(D / "THEORY_CHECK113.json").open("w"),
)
stage(
    7,
    "Execute exhaustive child-class and sparse-predicate comparison",
    """Enumerate every legal child of all reachable nonterminal 3x3 parents and 700 sampled reachable 7x7 parents; compare class algebra to direct window classification, profile identity and sparse continuation to full profile and prior delta. Counters actual in THEORY_CHECK113.json. Not new minimax theorem; previous soundness tests inherited and native regressions planned.""",
    [D / "THEORY_CHECK113.json"],
)
# Actual prior roots sample uniformly over all recorded core moves; distinct board canonical later.
roots = []
for f in sorted(RUN112.glob("dev/*.jsonl")) + sorted(RUN112.glob("arena/*.jsonl")):
    for l in f.open():
        g = json.loads(l)
        h = [int(t) for t in g["opening_id"].split("_")[1:]]
        a = b = 0
        for i, m in enumerate(h):
            if i % 2 == 0:
                a |= 1 << m
            else:
                b |= 1 << m
        for r in g["moves"]:
            roots.append((a, b))
            a, b = b, a | (1 << r["best"])
ct = C.Counter()
unique = list(dict.fromkeys(roots))
rng = random.Random(1139)
for a, b in rng.sample(unique, min(100, len(unique))):
    verify_parent(a, b, 7, 4, ct)
write(
    D / "HISTORICAL113.json",
    dict(
        counts=dict(ct),
        population=len(roots),
        distinct=len(unique),
        scope="actual past root board sample, all legal children; not live materialization or independent game performance",
        sources={
            str(f): sha(f)
            for f in sorted(RUN112.glob("dev/*.jsonl"))
            + sorted(RUN112.glob("arena/*.jsonl"))
        },
    ),
)
stage(
    8,
    "Use actual historical roots to quantify sharing work opportunity",
    """Historical root sample replay with exact class and sparse identities, no new performance credit. Use native telemetry to measure actual materialized siblings. Keep S5/B5/T5 independent. More independent evaluator seeds and larger teacher data pilot planned, scope not sufficient for generalization confirmation.""",
    [D / "HISTORICAL113.json"],
)
stage(
    9,
    "Bind shared class and sparse index to native expansion",
    """Add modes8=S5,9=B5,10=T5 flags4096,8192,16384 plus base23. S5 direct profile, B5 shared class, T5 shared class+sparse delta. Batch local parent context before apply, only if n_pending>=2 and valid 7x7 k4; fallback single exact E5/S5. Parent classification once per batch, record actual scan count; per-child profile work and sparse incidence counters. Existing TT/evaluator/cache semantics unchanged. Old E5 full profile comparator compiled same binary; optional direct native audit in tests. Freeze actual new binary and panels. No mandatory new policy switches on baseline.""",
)
stage(
    10,
    "Close mathematical contract and hand off native implementation",
    """Complete scoped R1-R10 with exact derivation and finite evidence. C1-C10 new panel, RED/GREEN, actual code, matched experiments, fresh training pilot and durable result. No native subagent, no full CI or GPU assumption. No automatic next loop.""",
)
