from checkpoint125 import *
from math125 import *

assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin124-preservation-20261202",
    ).split()[0]
    == BASE
)
s = read(P124 / "SOURCE124.json")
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
    P124 / x
    for x in (
        "REPORT124.json",
        "AUDIT124.json",
        "DIAGNOSTICS124.json",
        "MATHHARNESS124.json",
        "PLAN124.json",
        "TIMING124.json",
    )
] + [
    P2D / "PREREG_HELDOUT.json",
    P2D / "evidence/heldout/VERDICT.json",
    P2 / "results_p2/exit/exit1.pt",
    RUN124 / "mcts_demo124",
    P110 / "R05_THEORY.md",
    P113 / "TRAINLOCK113.json",
]:
    src["inputs"][str(f)] = sha(f)
src["books"] = s["books"]
src["books_scope"] = (
    "Inherited checked source anchors only; use decision distortion and dynamic policy difference, no new book page claims."
)
write(D / "SOURCE125.json", src)
w = read(P124 / "MATHHARNESS124.json")
m = w["seq124_proposal"]["masses"]
w["seq125_proposal"] = dict(
    masses={"W": m["W"], "X": m["X"], "E": m["W"], "F": m["W"], "H": m["W"]},
    evidence_ids=[],
    scope="new exact prefix and short-horizon mutations of W; same prior, no old evidence repeated",
)
write(D / "MATHHARNESS125.json", w)


def st(i, note, body, files=[]):
    f = md(f"R{i:02d}.md", body)
    commit(f"R{i:02d}", note, [f, *files])


st(
    1,
    "Lock completed Origin124 and shift to paid NN economics",
    """Origin124 C10 verified, W/T exact path and 89.5% timing recurrence reduction but whole CPU near equal; I savings sparse. Goal same final W move at fewer actual paid NN rows. W=16 visit+two 64 query proof branches. E certifies both candidate ranks before proof; F buys stable prefix separately. H fixed8+same proof is unsafe-budget comparison. X strong nonalias. Fresh actual reached states and paired games; native agents NOT_RUN serial fallback, same frozen models, no new adequate evaluator training.""",
    [D / "SOURCE125.json", D / "checkpoint125.py", D / "theory125.py"],
)
st(
    2,
    "Ground fixed-visit stopping and dynamic computation value",
    """Baier/Winands Time Management for Monte Carlo Tree Search IEEE TCIAIG8(3)301-314 (2016), https://ieeexplore.ieee.org/abstract/document/7120913, author draft https://dke.maastrichtuniversity.nl/m.winands/documents/time_management_for_monte_carlo_tree_search.pdf STOP criterion compares visit gap to estimated remaining rollouts; estimate and multiplier<1 lack deterministic guarantee. Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html explicitly value computation by eventual action. Kaufmann/Koolen NeurIPS2017 https://proceedings.neurips.cc/paper_files/paper/2017/hash/a6d259bfbfa2062843ef543e21d7ec8e-Abstract.html stochastic best-arm confidence intervals, not our fixed-policy equivalence. Official abstracts and Exa/SciSpace/Parallel source excerpts verified. Derive count-bound extension to exact overlay and ordered proof branches, not novelty of raw visit gap. Reuse Origin110 bounded prefixes and 123 Wager/Polyanskiy-Wu decision loss. No imported stochastic independence theorem.""",
)
st(
    3,
    "Define immutable root exact states and fixed proof schedule",
    """W runs serial fresh B5 root, fixed16 visits then sorted top2 unknown visible arms by (n,index) descending; proof124 W branch1 child+1, branch2 child-1, independent64 query caps, early exact win ends. No proof overlay into future MCTS, only final readout. Root edge child terminal_value is immutable (node.rs), candidate list OnceLock; require all legal edges materialized and visible, candidate_count==legal, nonterminal expanded root, normal mode1 fixed nonraw no forced search. Under supported run no_edges at root impossible: root expanded, >=1 edge, positive visible, prune excludes only when other viable, max_depth at depth0 not limiting. Every serial backup increments exactly one root count. Future <=16-t visits and <=16-t paid NN rows. Root certificate early exits unchanged. Unsupported configuration uses exact original W schedule, no early speculation.""",
)
st(
    4,
    "Construct stable-prefix proof acquisition and comparison",
    """E: when both ranks (or all available if fewer2) stable, acquire W proof branches early once, no mutation of resident MCTS, then stop only if final readout invariant; otherwise finish original prefix and reuse exact proofs. F: acquire each stable rank separately, including first root win before second rank known, same total proof work. If no early certificate, execute remaining missing W branches at16. H: run W proof at8 without stability certificate, explicitly risky; no claims equivalence. All use same frozen evaluator and root certs. Test E/W, F/E, H/W, F/X; F/W and F/X on prior scratch models. Actual matched-prefix NN and proof cost, no cross-request cache. Theoretical objective exact decision preservation before optimizing heuristic policy.""",
)
st(
    5,
    "Derive visit order and exact-overlay stopping",
    """For ordered rank (n_i,i), after r additional visits n'_i=n_i+k_i, k_i>=0,sum k_i<=r. If (n_i,i)>(n_j+r,j) for every lower-rank competitor j then i outranks every such j for all admissible allocations. Inductively a prefix of first two unknown candidates is fixed. Each proof branch is deterministic function of board, candidate and ordinal goal; no visits/value dependence for W. Moving certified branch computation earlier leaves MCTS prefix unchanged and full proof overlay unchanged if all necessary branches eventually purchased. If first branch yields root +1 baseline stops before second; full materialization ensures exact win set otherwise immutable. After proof overlay, exact readout prioritizes first known +1 (constant), else if all known restrict to highest exact value, otherwise restrict to nonloss when viable. Eligible set is fixed; same count bound over eligible competitors ensures readout invariant. With exact early stop all admissible continuation allocations produce same W move, not necessarily minimax optimal. If no cert continue to16. At most one purchase per rank; same proof queries as W and paid NN saving <=remaining visits, not equal (exact backups free). Game path identical under deterministic same opponent by induction. A heuristic shorter horizon H is not guaranteed; compare actual. Information: conditional entropy of fixed reference recommendation zero in certified fibres; cost reduction with zero reference-action distortion. FEP-inspired decision-risk/cost and IIT-inspired combining immutable exact information and count bounds, no literal Phi. Gibbs weights measure actual paired work not claim human signature. Wolfram verified strict scalar count inequality.""",
)
st(
    6,
    "Audit ties, materialization, exact loss, and no premature proof overlay",
    """Lexicographic index tie matters: n_i=n_j+r safe only when i>j. Exact losses excluded only in non-all-known viable case; draw priority only all-known. Early proof +1 can stop with only first rank stable; other early unknown or loss does not allow ignoring second. Freeze full edge identity and actual root legal count, no dynamic raw/forced/parallel. If no early proof, same W code at16. No extra proof or NN in certified variants, no hidden future labels; early branch trace stored and matched by rank. Fixed 8 H may not match W; preserve failures. Scope deterministic fresh 7x7/4 only.""",
)
with (D / "THEORY_CHECK125.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math125.py")], check=True, stdout=o)
st(
    7,
    "Execute exhaustive finite visit and readout tests",
    """Enumerated 4-arm visit vectors and immutable exact statuses including draws, every remaining allocation through3, verified candidate prefix and final readout. Actual theorem is general finite integer argument; tests finite. No statistical safety for H.""",
    [D / "THEORY_CHECK125.json"],
)
ct = Counter()
sources = {}
# Reconstruct prefix from actual old W receipts. Use final certificates
# only for the offline oracle diagnostic after proving rank identity.
for f in (
    RUN124 / "arena/W__T.jsonl",
    RUN124 / "CAUSALDEV124.jsonl",
    RUN124 / "CAUSALTEST124.jsonl",
):
    sources[str(f)] = sha(f)
    for line in f.open():
        row = json.loads(line)
        zs = (
            [z for z in row["moves"] if z["side"] == "X"]
            if "moves" in row
            else [row["arms"]["W"]]
        )
        for z in zs:
            r = (z.get("meta") or {}).get("reinvest114") or {}
            d = r.get("decision117")
            if not d:
                continue
            a = [dict(x, n=0) for x in d["base"]["arms"]]
            ct["roots"] += 1
            if not d["base"]["visible"] == len(a) == d["base"]["legal"]:
                continue
            ct["fully_visible"] += 1
            for name in ("E", "F"):
                aa = [dict(x, n=0) for x in a]
                bought = 0
                stop = 16
                proofs = d["proofs"]
                for t, s in enumerate(r["steps"], 1):
                    aa[s["arm"]]["n"] += 1
                    if t >= 16:
                        break
                    cand, k = stable(aa, 16 - t)
                    if name == "E" and k != len(cand):
                        k = 0
                    if k > bought:
                        assert cand[:k] == d["candidates"][:k]
                        bought = k
                    if bought:
                        h = [dict(x) for x in aa]
                        for p in proofs[:bought]:
                            if p["value"] is not None:
                                h[p["index"]]["exact"] = p["value"]
                        if any(x["exact"] == 1 for x in h) or (
                            bought == len(cand) and invariant(h, 16 - t)
                        ):
                            assert rec(h) == r["recommended_idx"]
                            stop = t
                            break
                ct[name + "_early"] += stop < 16
                ct[name + "_visits_saved"] += 16 - stop
                ct[name + "_nn_saved"] += sum(s["nn"] for s in r["steps"][stop:])
write(
    D / "HISTORICAL125.json",
    dict(
        counts=dict(ct),
        sources=sources,
        scope="retrospective actual W prefix and proof outcomes only after stable rank; no new independent performance credit",
    ),
)
st(
    8,
    "Measure historical actual paid-prefix headroom",
    """Reconstruct immutable root ranks from actual W traces on previous core and reached panels; exact final certificates used retrospectively only when rank fixed, count physical suffix NN savings separately. This is not live policy evidence and no weight update from reused labels.""",
    [D / "HISTORICAL125.json"],
)
st(
    9,
    "Specify resident implementation and actual experiments",
    """New decoder kinds35/36/37, E/F/H, special serial run hook, pure rank and readout helpers. Preserve W code and scope, new branch routine same run124 16+48, ordinal receipts; no proof overlay until final recommendation. Final decision base.at actual visit count, purchases at actual prefix times. Actual 16+16 reached roots and12 arena/6 transfer families, same physical evaluator, two fixed opponents, independent reference path and rank replay. Same baseline T/X source traces. Test all stages; if low savings do not retune.""",
)
st(
    10,
    "Close scoped exact prefix theory",
    """R1-R10 complete; direct proof, finite enumeration and historical actual headroom; C1-C10 implement and test. Prior 124 preserved and no automatic Origin126.""",
)
