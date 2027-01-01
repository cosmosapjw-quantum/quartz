from checkpoint129 import *
import collections as C, itertools

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote", "origin", "refs/heads/research/quartz-origin128-resident-20261202"
    ).split()[0]
    == BASE
)
s = read(P128 / "SOURCE128.json")
src = dict(
    base=BASE,
    tree=git("rev-parse", "HEAD^{tree}"),
    p2=git("rev-parse", "research/quartz-p2-native-20261201"),
    original_blobs={},
    inputs={},
    books=s["books"],
)
for p, h in s["original_blobs"].items():
    got = hashlib.sha256(
        subprocess.check_output(["git", "show", p], cwd=ROOT)
    ).hexdigest()
    assert got == h
    src["original_blobs"][p] = got
for f in (
    [
        P128 / x
        for x in (
            "REPORT128.json",
            "AUDIT128.json",
            "MATHHARNESS128.json",
            "PLAN128.json",
            "TRAIN128.json",
            "TRAINLOCK128.json",
        )
    ]
    + [
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2 / "results_p2/exit/exit1.pt",
        RUN128 / "mcts_demo128",
        RUN128 / "H_history128.pt",
        RUN128 / "S_history128.pt",
    ]
    + [
        ROOT / x
        for x in (
            "src/mcts/resident128.rs",
            "src/mcts/select.rs",
            "src/mcts/backup.rs",
            "src/mcts/node.rs",
            "src/mcts/tt.rs",
            "src/mcts/identity127.rs",
            "src/mcts_server.rs",
        )
    ]
):
    src["inputs"][str(f)] = sha(f)
write(D / "SOURCE129.json", src)
w = read(P128 / "MATHHARNESS128.json")
m = w["seq128_proposal"]["masses"]
w["seq129_proposal"] = dict(
    masses={
        "F": m["F"],
        "E": m["E"],
        "D": m["E"],
        "T": m["E"],
        "R": m["R"],
        "U": m["R"],
    },
    evidence_ids=[],
    scope="exact implementation mutations, credit measured cost only for semantic aliases; no reused historical reward",
)
write(D / "MATHHARNESS129.json", w)


def st(i, note, body, fs=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *fs])


st(
    1,
    "Lock actual parent and physical computation target",
    """Origin128 E exact evaluator cache gave 9.68% actual NN savings, while R changed choices and L/A nominal visit credit did not reliably save NN. Scope exact implementation mutations of F/E/R with full history, strict typed identity, serial B64 PUCT+W proof, same frozen model and no controller refresh during search. Native agents NOT_RUN. Preserve P2 and no new training claim. Primary hypothesis: eliminate board reconstruction and repeated atomic updates without changing logical search. Historical actual full path repetition may be sparse; keep wider deferred-board graph walk.""",
    [D / "SOURCE129.json", D / "checkpoint129.py", D / "theory129.py"],
)
st(
    2,
    "Ground solved-state search and moment arithmetic",
    """Winands/Bjornsson/Saito Computers and Games 2008 pp25-36 §4.1/4.2 (primary abstract and author excerpt https://dke.maastrichtuniversity.nl/m.winands/documents/uctloa.pdf): solved values can alter selection/backprop, unlike our exact fixed-policy replay. Cazenave arXiv:2104.04278 separates evaluation table from search tree; new graph walk keeps stats unchanged. Sezener-Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html value of computation tied to eventual action. Welford Technometrics4 (1962)419-420 doi:10.1080/00401706.1962.10490022; Chan/Golub/LeVeque 1982 doi:10.1007/978-3-642-51461-6_3 group variance. Primary bibliographic records and Exa/SciSpace/Parallel excerpts, not a full paper theorem import. No novelty claim for tree reuse. Inherited book source anchors, no new page read.""",
)
st(
    3,
    "Define strict typed graph selection quotient",
    """Native select_core: no PW/no depth limit/no VL/no root noise/no Quartz qstate; all candidate edges materialized, fixed root loss mask; scores use f32 Q=(W as f32)/(n as f32) or exact child, optional FPU from parent; same highest-index tie. Full state is not needed for selection when graph/priors immutable; 3-word key successor adds current color bit and shifts newest-first 6bit history, flips side. TT exact mode2 and monotone occupancy ensure path has distinct node pointers and legal moves. On unknown leaf, reconstruct exact full Gomoku path from root then verify key and evaluate once. Terminal pseudo-leaf returns stored exact value without board reconstruction or NN; same audit key and logical TT visits.""",
)
st(
    4,
    "Construct exact implementation mutations",
    """E previous fresh+exact cache, D deferred board graph walk+same cache, T D with interval-certified repeated terminal path blocks, F fresh no cache anchor, R prior warm graph stats, U R with D/T. Exact aliases D/E,T/D,T/E,U/R; T/F isolates combined cache gain but same logical search. No game-policy optimization credit for alias wins. B64 default, independent opening families and separate transfer to old and Origin128 paired weak models if feasible. Use actual path records not hindsight to authorize contraction. Restrict interval contraction to FPU inactive, finite nonnegative c/prior, no graph changes; attempt after two consecutive identical free terminal paths, power-of-two block max16 with fallback. Always retain logical visits and full receipt sequence.""",
)
st(
    5,
    "Derive deterministic selection and certified block",
    """Induction on depth: at equal graph stats, native PUCT score depends only on n,w,prior,terminal value and parent stats; root pruning and tie unchanged; chosen edge same; strict typed successor key agrees with state transition; full graph path and leaf same. For each ancestor of terminal leaf with value v, backed reward r=(-1)^(remaining depth)*v. During k repetitions its selected edge count n+t and parent N+t, selected W follows serial floating additions of r, other edges' n,w fixed (monotone acyclic path). For 0<=t<k, W_t lies between endpoints computed by actual repeated f64 additions (monotonic). Bound Q via min/max of 4 f32 quotients from W endpoints and n endpoints (n>=1); if exact score override use fixed terminal Q. Exploration lower uses sqrt(N) and denom1+n+k-1; upper uses sqrt(N+k-1) and denom1+n. For competitors fixed Q and n, upper at N+k-1. Monotonic round-to-nearest of each nonnegative multiplication/division/sqrt and addition preserves interval bounds; reject nonfinite and unsupported FPU. If chosen lower lexicographically exceeds every competitor upper (score,index), all k selections at that ancestor equal reference; all ancestors satisfy => entire path identical through k visits by induction. Scores may tie; highest index wins. Root exact stop predicate invariant (immutable exact status). Repeated reward moment formula real M2'=M2+n*k/(n+k)*(q-r)^2 (n>0), verified Wolfram, but not bitwise equivalent to serial recurrence. Use exact same local f64 arithmetic order for n,w,M2, child RTT (n_old>=1 only) and parent totals, publish once under serial quiescence. Fields are disjoint by path depth; no virtual losses. Audit repeated node visits with exact identities and count multiplicity. No change to logical visit/NN sequence or proof. Information: deterministic terminal observation conditional entropy zero given exact leaf, but its count changes future decision, so do not discard logical transition. FEP-inspired reduction in redundant sensory reconstruction; IIT-inspired graph plus exact evidence channels, not literal Phi. Cost decision compares actual CPU, not entropy alone.""",
    [D / "math129.py"],
)
st(
    6,
    "Audit scope and floating point hazards",
    """Do not replace repeated W additions by k*r or variance by closed formula unless exact arithmetic proved. Counterexample float addition nonassociativity; local recurrence bit-for-bit. Graph walk only in scoped resident128 path with strict TT, no lazy expansion before selection; check full candidates, leaf key, actual eval rows. Path repeat certificate fails closed for FPU, nonfinite/overflow or tie. Preserve RTT and virtual loss checks and identity audit visits; no changes to global fingerprint, default paths or other games. Add graph-state digest covering each node and every outgoing edge count/W/M2/RTT/priors/child identity; digest diagnostic not proof, focused direct bit equality test. Timing includes receipts, separate in-loop timings excluding full graph digest and proof. Old/new default path semantic control. No statistical strength claim from exact aliases.""",
)
with (D / "THEORY_CHECK129.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math129.py")], check=True, stdout=o)
st(
    7,
    "Execute independent interval arithmetic and variance checks",
    """50,000 seeded floating-point interval cases, check all intermediate scores, strict certificate implications, and exact rational repeated-return M2 merge. Numerical reference uses explicit float32 operation order. Native boundary and exact arithmetic tests next.""",
    [D / "THEORY_CHECK129.json"],
)
ct = C.Counter()
hist = C.Counter()
sources = {}
for split in ("dev", "arena", "transfer"):
    for f in sorted((RUN128 / split).glob("*.jsonl")):
        sources[str(f)] = sha(f)
        for l in f.open():
            for z in json.loads(l)["moves"]:
                r = z["meta"]["resident128"]
                ss = r.get("steps", [])
                for k, g in itertools.groupby(
                    ss, key=lambda s: (tuple(s["path"]), s["leaf_value"], s["nn"])
                ):
                    g = list(g)
                    ct["visits"] += len(g)
                    if k[-1] == 0:
                        ct["free"] += len(g)
                        ct["free_path_nodes"] += len(g) * len(k[0])
                        ct["runs"] += 1
                        ct["potential"] += len(g) - 1
                        if len(g) > 1:
                            hist[len(g)] += 1
                            ct["repeat_runs"] += 1
                            ct["repeat_path_nodes"] += (len(g) - 1) * len(k[0])
                        ct["after_two_repeat_potential"] += max(0, len(g) - 2)
write(
    D / "HISTORICAL129.json",
    dict(
        counts=dict(ct),
        histogram=dict(hist),
        sources=sources,
        scope="prior actual adjacent identical free paths only; not prospective certified performance",
    ),
)
st(
    8,
    "Recompute actual full-path repeat opportunity",
    """Actual 172 prior direct games, all 50,770 visits; 36,905 free, only309 adjacent identical path/value free repeats, no transfer repeats. Thus path-block batching alone has small ceiling; deferred board reconstruction applies to all exact leaves. Preserve historical repeat histogram and hashes, no new credit.""",
    [D / "HISTORICAL129.json"],
)
st(
    9,
    "Translate exact quotient to resident code and tests",
    """Add graph_select129 in select.rs sharing score helpers, typed key transition, native terminal block interval and bitwise repeated local backup, TT repeat audit + graph state digest. New optional contraction129=0/1/2, audit129 bool; no default change. Independent Python existing full path, tensor, proof replay with new counters; paired exact per-turn semantic comparison incl graph digest, actual physical forward. Dev4,arena8,transfer4, timing6 independent families; separate old/new and B128 diagnostics. Scope no new training, use verified existing model artifacts. Resource bound, no automatic next cycle.""",
)
st(
    10,
    "Close theory and hand off exact code",
    """R1-R10 complete; theorem distinguishes deterministic evidence from logical computational state. Implement exact graph walk and safe block replay, measure actual cost. Preserve original goal and no production promotion.""",
)
