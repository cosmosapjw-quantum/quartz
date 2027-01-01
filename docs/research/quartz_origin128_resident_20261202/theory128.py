from checkpoint128 import *
from collections import Counter

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin127-typed-identity-20261202",
    ).split()[0]
    == BASE
)
s = read(P127 / "SOURCE127.json")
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
        P127 / x
        for x in (
            "REPORT127.json",
            "AUDIT127.json",
            "MATHHARNESS127.json",
            "PLAN127.json",
            "HIGH_SUMMARY127.json",
        )
    ]
    + [
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2 / "results_p2/exit/exit1.pt",
        RUN127 / "mcts_demo127",
        P113 / "TRAINLOCK113.json",
    ]
    + [
        ROOT / x
        for x in (
            "src/mcts/mod.rs",
            "src/mcts/tt.rs",
            "src/mcts/identity127.rs",
            "src/mcts/backup.rs",
            "src/mcts_server.rs",
            "src/mcts/expand.rs",
            "src/mcts/select.rs",
            "src/mcts/adaptive117.rs",
        )
    ]
):
    src["inputs"][str(f)] = sha(f)
for f in sorted((P2 / "results_p2/exit").glob("*selfplay*.jsonl")):
    src["inputs"][str(f)] = sha(f)
write(D / "SOURCE128.json", src)
w = read(P127 / "MATHHARNESS127.json")
m = w["seq127_proposal"]["masses"]
w["seq128_proposal"] = dict(
    masses={**{a: m["J"] for a in "FECRLA"}, "H": m["H"], "S": m["S"]},
    evidence_ids=[],
    scope="inherited proposal for new intervention; no duplicate old data",
)
write(D / "MATHHARNESS128.json", w)


def st(i, note, body, fs=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *fs])


st(
    1,
    "Lock parent and isolate resident handoff economics",
    """Origin127 strict typed identity removed actual high-budget history alias; now investigate information inheritance on real consecutive turns. F fresh, E fresh+exact evaluator memory, C retain expanded graph but zero all mutable statistics, R retain graph/statistics with same additional budget, L total nominal visit credit, A inertia-aware partial credit. Fixed full-history strict mode2, CPU serial, one frozen model per side/game, B64 additional for F/E/C/R. Same scoped exact root and B5 leaf oracle, same W124 post-proof, plain PUCT (new common contract not original W16). Prior P2 unchanged. Native subagents NOT_RUN; no GPU utility found, full adequately trained independent evaluator deferred; construct paired training dataset and bounded common-initialization training if feasible.""",
    [D / "SOURCE128.json", D / "checkpoint128.py", D / "theory128.py"],
)
st(
    2,
    "Ground reuse and count regularization",
    """Soemers et al (CIG2016, arXiv:2407.03049) tree reuse in deterministic GVGP; Novitsky et al arXiv:2412.13128/IEEE RA-L2025 reuse in belief-space planning, different stochastic setting; Grill et al ICML2020 https://proceedings.mlr.press/v119/grill20a.html regularized policy optimization interpretation; Sezener-Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html eventual decision utility. Official abstracts, Exa/SciSpace/Parallel excerpts checked, no imported proof or novelty claim for tree reuse. Czech et al ICAPS2021 and Cazenave inherited distinction node-stat vs evaluator memory. Wager/Polyanskiy-Wu inherited source anchors; no new book pages claimed.""",
)
st(
    3,
    "Define exact transferable quantities and actual visit ledger",
    """For edge (s,a), backup value is from parent mover perspective, independent of current designated root. Under strict same key and frozen model, re-root does not require sign flip on internal edges; ancestor path return negates by removed ply parity only if transported explicitly. Exact game certificates and NN priors remain meaningful. Old returns are selected-path empirical evidence, not iid samples of a new search policy; retaining expansion alone changes future selection frontier. Actual new visits = final root n_total - initial post-reset n_total, paid calls delta from original counting evaluator incl at most1 root evaluation; no nested wrappers. B64 at each own turn; at most B+1 logical requests. Old visit mass not new resource use. History extension exact and two or more moves; fail closed on mismatch, no intermediate expansions; root pseudo-terminal fallback fresh (exact root cert beforehand).""",
)
st(
    4,
    "Mutate exact memories into selective computation policies",
    """F fresh no cache, E fresh with Origin126 exact reachable LRU, C warm graph all table-reachable node/edge n,w,M2,rtt cleared (not just current subtree, old TT nodes may reconnect), R full warm fixed additional B, L buys max(0,B-oldN) new visits, A requires at least ceil(B/2) new visits and enough visits to make inherited rival mathematically able to overtake leader. If old gap exceeds B, zero all graph statistics, not stale visit readout. F/E same native request stream expected; C/R/A/L are distinct search policies. Root shallow cert always identical and zero paid; clear resident on certified turns for clean bounded semantics. Compare actual paired games and matched-history replay. No global NN cache, no default change.""",
)
st(
    5,
    "Derive inheritance bias and adaptive fresh-budget lower bound",
    """Let old n returns mean q, new m mean p at same action. Pooled mean minus new mean = n/(n+m)(q-p), bounded by 2n/(n+m) for returns in [-1,1]. This is exact empirical mixture, no statistical calibration. For deterministic empirical distributions total variation between mixture and new distribution equals old fraction times TV(old,new). Edge-local sign stays fixed by node state, not tree depth. Visit count readout uses (n,index) descending among nonloss eligible unless exact win or all known. If top i and runner j, minimal additional visits allocated to j needed to overtake i with i frozen is d=n_i-n_j+1{j<i}. For d>B every feasible B-new schedule preserves old top vs every rival (ignoring new proof overlay); A resets mutable stats but retains immutable typed graph in this case. Else A buys max(ceil(B/2),B-oldN,d) capped B; rival CAN overtake, not guaranteed selected. L may buy zero and A can avoid this. Neither ensures fresh-path parity, nor iid regret. For F/E exact cache, same logical transitions and decision given full tensor equality. For C, zero edge and node statistics, virtual loss zero, reset RTT across all reachable table nodes; graph pre-expansion changes frontier hence no F equivalence. FEP-inspired cost of re-observation vs old belief inertia; IIT-inspired complementary information channels, not literal Phi. Gibbs proposal credit from actual matched comparison, no signature-target tuning. Wolfram checked pooling identity.""",
    [D / "math128.py"],
)
st(
    6,
    "Check root handoff safety and counting contracts",
    """No arbitrary board-key promotion, compare complete identity with independently restored target history. Traverse only already-materialized edges, never expand intermediate roots; reject non-extension unless explicit reset, discard terminal/pseudo-terminal root and construct fresh with raw evaluator. Drop table on reset, on missing edge or root cert. Exact search profile fixed, no parallel or cross-evaluator inheritance, request config signature bound to model claim, Python state hash checked at game boundaries. Node visits sum outgoing counts, exact f64 moments within arithmetic roundoff; reset whole live TT plus reachable evicted node graph. Same cached NN output under fixed eager CPU. A uses rank of eligible at start, proof later may alter readout. All exact known may stop before requested visits; receipt records actual. No stale meta.best_move, use explicit readout.""",
)
with (D / "THEORY_CHECK128.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math128.py")], check=True, stdout=o)
st(
    7,
    "Execute exact finite count and mixture checks",
    """Enumerated finite rational means and 4-arm inherited count vectors, all eligible subsets and B1/2/4/8. Test minimum rival-overturn count, A fresh quota and reset condition, empirical TV identity. No strength claim from finite enumeration.""",
    [D / "THEORY_CHECK128.json"],
)
ct = Counter()
sources = {}
# Previous selected-node identities provide offline promotion opportunity
# along the next actual own turn, not evidence of retained subtree visits.
sys.path.insert(0, str(P127))
from math127 import key

for f in sorted((RUN127 / "arena").glob("*.jsonl")):
    sources[str(f)] = sha(f)
    for line in f.open():
        g = json.loads(line)
        h = g["opening"]["moves"].copy()
        prev = {}
        for z in g["moves"]:
            a = z["alias"]
            side = z["side"]
            t = (z.get("meta") or {}).get("tt127")
            if side in prev:
                old = prev[side]
                ct["next_turn_after_audited"] += 1
                k = key(h, 0 if a in "HJKQ" else len(h))
                ct["target_selected_before"] += tuple(k) in old
            if t:
                prev[side] = set(map(tuple, t["visited_inputs"]))
            else:
                prev.pop(side, None)
            h.append(z["best"])
write(
    D / "HISTORICAL128.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="selected input identities at previous search only, not actual promotion success or visit mass",
    ),
)
st(
    8,
    "Measure historical selected-root transfer opportunity",
    """Use actual prior full typed selected identities and subsequent real root history. Count target present among previous visited inputs, not actual retained path existence; no new credit. Observe actual promotion in native code next.""",
    [D / "HISTORICAL128.json"],
)
st(
    9,
    "Specify code and paired experiment",
    """Opt-in resident128 modes0..4 and explicit reset128+complete moves126+model identity, strict tt127=2. Separate serial run with proof overlay, exact receipt root history, previous/inherited/start/end visits, old/pre/post arms, per-step physical logical count, proof and cache. 4 dev,10 arena,4 transfer,4 replay families, fixed B64, actual game paths; no pooled old evidence. Same prior paired label dataset (P2 teacher actual histories, group split before augmentation, crossfold board duplicates excluded), CPU training separate if feasible. No automatic Origin129.""",
)
st(
    10,
    "Close theory and hand off native protocol",
    """R1-R10 actual result and finite checks; C1-C10 implement, run and verify. No claim that retained search samples are independent, prior P2 intact.""",
)
