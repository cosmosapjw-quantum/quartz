from checkpoint127 import *
from collections import Counter

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin126-history-memory-20261202",
    ).split()[0]
    == BASE
)
s = read(P126 / "SOURCE126.json")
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
        P126 / x
        for x in (
            "REPORT126.json",
            "AUDIT126.json",
            "MATHHARNESS126.json",
            "PLAN126.json",
        )
    ]
    + [
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2 / "results_p2/exit/exit1.pt",
        RUN126 / "mcts_demo126",
        P113 / "TRAINLOCK113.json",
    ]
    + [
        ROOT / x
        for x in (
            "src/game.rs",
            "src/games/gomoku.rs",
            "src/mcts/tt.rs",
            "src/mcts/expand.rs",
            "src/mcts/select.rs",
            "src/mcts/mod.rs",
            "src/mcts_server.rs",
            "src/mcts/eval.rs",
        )
    ]
):
    src["inputs"][str(f)] = sha(f)
write(D / "SOURCE127.json", src)
w = read(P126 / "MATHHARNESS126.json")
m = w["seq126_proposal"]["masses"]
w["seq127_proposal"] = dict(
    masses={
        "W": m["W"],
        "H": m["H"],
        "S": m["W"],
        "J": m["H"],
        "K": m["H"],
        "Q": m["H"],
    },
    evidence_ids=[],
    scope="nearest-parent proposal, not independent historical reward",
)
write(D / "MATHHARNESS127.json", w)


def st(i, note, body, fs=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *fs])


st(
    1,
    "Lock actual parent and separate three state identities",
    """Origin126 history H promising but TT still board-hash keyed. Scope single search_nn Gomoku7/4 serial CPU, frozen EXIT1 and two earlier scratch models, old default unchanged. Compare W/H board TT with exact identity S/J, K terminal quotient and Q canonical root ordering. Distinguish input restoration from graph policy. Independent adequate evaluator training and full subtree re-root deferred; native subagents unavailable. Exact game state (B,W,side,rule); evaluator state additionally ordered recent suffix; search node statistics depend on graph and policy.""",
    [D / "SOURCE127.json", D / "checkpoint127.py", D / "theory127.py"],
)
st(
    2,
    "Ground history interaction and graph statistics",
    """Czech Korus Kersting ICAPS2021 Improving AlphaZero Using Monte-Carlo Graph Search, arXiv:2012.11045, primary abstract and HTML section on transpositions: authors note history-dependent NN input violates identical-position assumption, separate edge/node and update path. Cazenave arXiv:2104.04278 inference-only table distinct from graph. Kishimoto/Mueller AAAI2004 GHI concerns rule-history/repetition, not same problem as history-dependent evaluator in monotone Gomoku. Li Walsh Littman state abstraction ISAI2006 context; no imported theorem. Exa, SciSpace, Parallel and official abstracts used; arXiv HTML web retrieval failed, source excerpts used for motivation only. Inherited Wager and Polyanskiy-Wu source anchors; no new book pages.""",
)
st(
    3,
    "Define exact three-word key and successor congruence",
    """Absolute black/white 49-bit masks plus side bit42 and seven newest-first 6-bit nonzero move codes (m+1, zeros padding). 17 planes uniquely recover masks, side, and suffix from consecutive symmetric differences; equal key iff equal actual binary encoder tensor at fixed 7x7/4. Successor adds stone to proper color and shifts suffix, hence equal keys give equal next keys for any legal move. Game-only masks/side suffice for exact minimax and proof; not sufficient for evaluator or graph selection. Use full-key equality in request-local interner mapping each tuple to unique u64 mixed ordinal (mix64 bijection); no hash-only equality. TT bucket eviction can lose reuse but cannot merge different interned keys. Existing QIPC fingerprint remains a separate issue, global cache disabled.""",
)
st(
    4,
    "Construct typed memory variants and negative control",
    """W reset + legacy board TT audit; H full history + legacy audit; S reset + strict history interner; J full history + strict interner; K J with exact terminal/decided leaf quotient by game state and exact value; Q J with root occupied order sorted and last_move cleared to isolate history-plane effect against S. All use same W16 proof search, no cache or fit. Actual TT bind pointer to first full identity; count distinct-key merges, selected mismatches (expanded and unresolved separately); strict mode asserts no mismatch; K allows terminal only same game/value. High-budget fixed A1 diagnostic uses same TT interventions and actual inputs; no expectation of semantic equality across TT policies. Test actual 4-ply transposition witness. Distinct costs and strength.""",
)
st(
    5,
    "Prove typed quotient and bounded decision information",
    """At fixed rule, game-state projection is a deterministic game bisimulation: legal moves, terminal, reward and projected successors agree. Full evaluator key is a congruence by explicit suffix transition; safe equality of NN evaluations for fixed deterministic model, not enough to preserve tree-vs-DAG statistics. Exact leaf sharing requires matching game state and exact value, no outgoing candidates, incoming edge-local visit/value; local backup reward same; global TT eviction/visit totals and other controller state can still change, so test rather than claim trajectory equivalence. For hidden history H and game state S, conditional decision loss due to ignoring H is E[max_a u(a,S,H)|S]-max_a E[u(a,S,H)|S]>=0 by max convexity; equality iff common maximizing action (finite positive support). This is Bayes information value for true utility, not arbitrary NN scores; perfect game-theoretic value independent of H gives zero, finite learned evaluator may differ. IIT-inspired joint channels and FEP acquisition/reuse distinction, not Phi/free-energy biological claim. Gibbs proposal credits from actual comparisons. Wolfram parity of negamax under same ply checked.""",
    [D / "math127.py"],
)
st(
    6,
    "Audit exactness and potential failure",
    """64-bit board Zobrist equality is not exact game identity; interning uses exact 3 words with scoped 7x7/4, nonzero ordered move codes, domain-separated terminal tag and value. No global cache or training mutation; identity mode travels through clone/apply/undo. Audit pointer identity rather than conflating table slot with node; same-game mismatch vs numeric collision classified. Root canonical ordering changes only occupied enumeration/unused last_move, verified source, no blanket equivalence claim. Reused proof values must be sound; existing proof scope retained. Full model identity fixed per fresh engine. No guarantee that history refinement improves strength or CPU; low16 may see no actual aliases. High-budget diagnostic gives opportunity not pooled strength.""",
)
with (D / "THEORY_CHECK127.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math127.py")], check=True, stdout=o)
st(
    7,
    "Execute finite identity and transition checks",
    """Enumerate all partial permutations on six cells and all reset cuts; exact packed key iff plane representation, every legal next transition; independent random suffix recovery and finite Bayes regret inequalities. Explicit two histories same board, different tensor witness. Native tests later.""",
    [D / "THEORY_CHECK127.json"],
)
ct = Counter()
sources = {}
for f in sorted((RUN126 / "arena").glob("*.jsonl")):
    sources[str(f)] = sha(f)
    import base64, zlib, struct

    for l in f.open():
        g = json.loads(l)
        by = {}
        for z in g["moves"]:
            for e in z["memo126"]["events"]:
                raw = zlib.decompress(base64.b64decode(e["input"]))
                key = (z["side"], *e["masks"], raw[-4:])
                out = (e["policy"], e["value"])
                if key in by and raw not in by[key]:
                    ct["board_new_history"] += 1
                    ct["different_output"] += all(out != v for v in by[key].values())
                by.setdefault(key, {})[raw] = out
                ct["logical"] += 1
write(
    D / "HISTORICAL127.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="previous arena same-side same-board tensor diagnostic; not actual native TT hit or new independent evidence",
    ),
)
st(
    8,
    "Recompute historical evaluator distinctions",
    """Actual prior arena input/output bytes grouped by side and absolute game identity; new history with different output demonstrates representation relevance. This is not a TT node hit counter; no MathHarness credit from repeated data.""",
    [D / "HISTORICAL127.json"],
)
st(
    9,
    "Specify native interner and actual observation contract",
    """State optional mode127, generic trait default None; request-local exact interner and pointer binding, actual selection visit audit, no default hash or QIPC mutation. W/H/S/J/K/Q fixed; new D4 family panels; full tensor trace through Origin126 trace-only memory. Native test old TT alias and strict key separation; actual high-budget roots, paired direct games, separate transfer, independent replay and frozen hashes. No cache or new training combined.""",
)
st(
    10,
    "Close typed state theory and hand off",
    """R1-R10 complete. Implement and measure actual TT aliases and costs; no automatic next cycle. Preserve prior P2 and old default.""",
)
