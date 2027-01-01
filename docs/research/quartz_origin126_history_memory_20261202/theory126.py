from checkpoint126 import *
from collections import Counter

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin125-paid-prefix-20261202",
    ).split()[0]
    == BASE
)
s = read(P125 / "SOURCE125.json")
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
        P125 / x
        for x in (
            "REPORT125.json",
            "AUDIT125.json",
            "DIAGNOSTICS125.json",
            "MATHHARNESS125.json",
            "PLAN125.json",
            "TIMING125.json",
        )
    ]
    + [
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2 / "results_p2/exit/exit1.pt",
        RUN125 / "mcts_demo125",
        P113 / "TRAINLOCK113.json",
    ]
    + [
        ROOT / x
        for x in (
            "src/games/gomoku.rs",
            "src/mcts_server.rs",
            "quartz/torch_inference_runtime.py",
            "quartz/eval_runtime.py",
            "src/mcts/mod.rs",
        )
    ]
):
    src["inputs"][str(f)] = sha(f)
src["books_scope"] = (
    "Inherited verified source anchors; no new page reads claimed; decision distortion and fixed-policy causal contrasts."
)
write(D / "SOURCE126.json", src)
w = read(P125 / "MATHHARNESS125.json")
m = w["seq125_proposal"]["masses"]
w["seq126_proposal"] = dict(
    masses={
        "W": m["W"],
        "X": m["X"],
        "C": m["W"],
        "H": m["W"],
        "R": m["W"],
        "P": m["W"],
        "M": m["W"],
    },
    evidence_ids=[],
    scope="equal nearest-parent mass, no repeated historical reward",
)
write(D / "MATHHARNESS126.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock parent and separate physical from logical evaluations",
    """Origin125 E/F almost no paid NN saving. New W/C board-reset baseline/cache and H/R/P actual-history baseline/cache/reachability memory; M same-turn only under true history. Same W16 proof and NN evaluator, no altered search budget, same actual NN inputs within each regime. Separate history effect H/W (nonalias), actual full paid rows via forward hook. X/A1 historical strong comparisons; no default change or new adequately trained evaluator. Native subagent NOT_RUN serial fallback.""",
    [D / "SOURCE126.json", D / "checkpoint126.py", D / "theory126.py"],
)
st(
    2,
    "Ground memory reuse without search-statistic merging",
    """Cazenave Batch Monte Carlo Tree Search arXiv:2104.04278 abstract and §3.3 source excerpt: separate inference table from tree stats, not a claim of novel caching. Czech/Korus/Kersting arXiv:2012.11045 graph search abstract: sharing statistics is a separate algorithm. Silver et al AlphaZero Science362 (2018) supplementary Table S1, history-stack input. Primary abstracts checked web and Exa/SciSpace/Parallel; no external theorem import. Speculative MCTS NeurIPS2024 caching synergy is distinct from our no-speculation contract. Inherited Wager finite paired counterfactual and Polyanskiy-Wu decision distortion. No new book pages claimed.""",
)
st(
    3,
    "Resolve actual encoder and cache identity",
    """src/games/gomoku.rs from_board_12 initializes recent_move_len=0, encode_planes_into 17 planes current perspective, last7 moves represented via rank, last plane black=1. Single search_nn board-only reconstructs root, applies hypothetical moves with history. Existing eval_runtime global cache keyed fingerprint or Python hash and disabled in P2. Exact new cache at actual torch inference boundary full float32 shape+bytes, per frozen model object and CPU single-row eager execution; no hash-only equality. Scope CPU 1 thread, eval mode, no compile, no shared multi-model or batch/GPU guarantee. Board-only identity not sufficient for NN. TT hash is a separate search identity, do not claim repair of history alias there.""",
)
st(
    4,
    "Construct history and retention mutations",
    """W=board reset no reuse, C=board reset game LRU, H=true validated complete move-history no reuse, M=true history per-search LRU, R=true history per-game LRU, P=true history game LRU pruned by absolute colored root containment. Cap128 entries, exact float32 inputs and full raw model output. Fresh side-specific reset per game, no cross-game or cross-evaluator reuse. H/W changes evaluator inputs, not safe equivalence. C/W and M/R/P vs H are exact controls with identical model/policy. Compare fresh8+12+8+4 family panels, core C/W,R/H,P/R,H/W,M/H and P/X, transfer P/H with prior two models; A1 fixed evaluator benchmark supplementary small comparison. No learned thresholds. Prior cached proof failed, salvage exact identity and causal reachable support instead.""",
)
st(
    5,
    "Derive exact cache and history support theorem",
    """For frozen deterministic evaluator F_theta(x), full tensor identity (shape,dtype,bytes) gives identical output, hence replacing a forward with identical stored output preserves each logical request, search transition, backup and reference recommendation by induction. Search budget counts logical requests, not physical rows. If physical rows L-H for logical L and hits H, net expected time saving per logical request h(cNN-cHit)-(1-h)cMiss; positive iff h>cMiss/(cNN-cHit+cMiss) when cNN>cHit. Cost units seconds; overhead of pruning included separately. For monotone placements, future absolute black/white masks contain current root masks, hence any cached input violating containment cannot be queried later in same game; pruning such entries does not remove future hits and with equal LRU capacity cannot reduce hit count (LRU stack of relevant keys). For root reset at depth d' from later root, if d'<7 and earlier root precedes by >=1 move, earlier search descendant includes at least one additional recorded old move absent from later-reset history. Their planes differ, even with same board and player. At d'>=7 a matching last7 suffix may restore identity. With complete history reconstruction, identical actual path gives identical inputs (regardless of root boundary). This is necessary opportunity not a guarantee that prior search visited actual future states. For exact evaluator reuse conditional action distortion zero under fixed transition; conditional response entropy zero given full key and frozen deterministic evaluator, decision-irrelevant recomputation. FEP memory reduces acquisition cost, IIT-inspired combined board/history/side identity vs board-only; no literal brain free energy/Phi or GM signature. Wolfram verified cost inequality.""",
    [D / "math126.py"],
)
st(
    6,
    "Separate free backup contraction from valid reuse",
    """Repeat path backup n'=n+k,w'=w+kv only in exact arithmetic, if same path chosen at every intermediate step, controller/snapshot/TT stats and root widening effects preserved; in Rust f64 repeated addition may round differently. Root repeated index does not prove same full path. No actual contraction implementation this cycle; quantify repeated free-root runs and preserve caveat. History parser checks board, player, unique/legal nonterminal replay; reject malformed requests rather than silently substitute. Cache modes only explicit frozen CPU single-row experiment, strict receipt includes full input bytes and output, exact per-game lifecycle; no training or global cache mixing.""",
)
with (D / "THEORY_CHECK126.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math126.py")], check=True, stdout=o)
st(
    7,
    "Execute finite history and retention verification",
    """Exact encoder reset tests and random monotone stream LRU retention tests, rational cache price and backup algebra; finite tests are not native claims. Independent input-byte and output replay after implementation.""",
    [D / "THEORY_CHECK126.json"],
)
ct = Counter()
sources = {}
for f in sorted((RUN125 / "arena").glob("*.jsonl")):
    sources[str(f)] = sha(f)
    for l in f.open():
        for z in json.loads(l)["moves"]:
            r = (z.get("meta") or {}).get("reinvest114") or {}
            if not r:
                continue
            ct["roots"] += 1
            prev = None
            run = 0
            for t in r["steps"]:
                ct["visits"] += 1
                ct["paid"] += t["nn"]
                ct["free"] += 1 - t["nn"]
                if t["nn"] == 0:
                    if prev == t["arm"]:
                        run += 1
                        ct["adjacent_free_same_root_arm"] += 1
                    else:
                        run = 1
                    prev = t["arm"]
                    ct["max_run"] = max(ct["max_run"], run)
                else:
                    prev = None
                    run = 0
write(
    D / "HISTORICAL126.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="actual prior free same-root-arm runs are upper opportunity only, not full path contraction",
    ),
)
st(
    8,
    "Measure prior actual free visits without inventing contraction",
    """Reconstruct actual prior paid/free and consecutive free same root-arm observations. Need full path and snapshot invariance to contract, so no new CPU credit from that diagnostic. Main paid-memory hypothesis motivated by exact encoder mismatch, not prior guessed hit rate.""",
    [D / "HISTORICAL126.json"],
)
st(
    9,
    "Translate to real evaluator and game protocol",
    """Opt-in history request moves126 validated by Rust, old absent-field identical; cache controller in torch_inference_runtime before actual forward, stores byte-exact results, no global cache. Native RED/GREEN actual and unit tests; model state identity, exact keys and all physical rows. Paired direct games with cold reset each game, fixed family panels and independent model transfer, input/output sequence parity, LRU/containment replay, strength comparison only H/W and P/X or P/A1. Timing includes receipts. No automatic Origin127.""",
)
st(
    10,
    "Close scoped theory and hand off",
    """R1-R10 complete with theorem and finite checks, actual prior free-backup diagnostic. C1-C10 actual code, native protocol, independent full game tests and per-stage publication. Free backup contraction deliberately deferred, no large training or broad NI.""",
)
