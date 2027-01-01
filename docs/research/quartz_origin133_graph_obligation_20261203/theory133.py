from checkpoint133 import *

old = ROOT / "docs/research/quartz_origin132_metacognition_mutation_20261203"
run132 = ROOT.parent / "quartz_origin132_metacognition_mutation_run_20261203"
assert (
    git("rev-parse", "HEAD") == BASE
    and git(
        "ls-remote",
        "origin",
        "refs/heads/research/quartz-origin132-metacognition-mutation-20261203",
    ).split()[0]
    == BASE
)
anchors = {
    x: git("rev-parse", x)
    for x in [
        "15f3a198:docs/QUARTZ_THEORY.md",
        "15f3a198:docs/CONTROLLER_NOTES.md",
        "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
        "3bcaa435:docs/legacy/mcts_study/v2.0/quantum-theory-foundations-v2.md",
        "7241ad0c:docs/THESIS.md",
    ]
}
sources = {
    str(f): sha(f)
    for f in [
        old / x
        for x in [
            "REPORT132.json",
            "HISTORY132.json",
            "MATHHARNESS132.json",
            "NEXT_MUTATIONS132.json",
            "CALIBRATION132.json",
            "NULL132.json",
            "ARENA_AUDIT132.json",
            "TIMING_SUMMARY132.json",
            "TRANSPORT_SUMMARY132.json",
        ]
    ]
    + [
        run132 / "mcts_demo132",
        run132 / "shadow_train.jsonl",
        run132 / "shadow_calibration.jsonl",
    ]
    + [
        ROOT / x
        for x in [
            "src/mcts/proof130.rs",
            "src/mcts/proof111.rs",
            "src/mcts/expand.rs",
            "src/mcts/meta.rs",
            "src/mcts/proof132.rs",
            "src/mcts_server.rs",
            "scripts/research/quartz_mutation_harness.py",
        ]
    ]
}
h = read(old / "HISTORY132.json")
write(
    D / "SOURCE133.json",
    dict(
        base=BASE,
        tree=git("rev-parse", "HEAD^{tree}"),
        anchors=anchors,
        inputs=sources,
        history_reports=h["report_count"],
        proposal_blocks=h["proposal_count"],
        prior_bank=h["bank"],
    ),
)


def st(i, title, body, files=()):
    f = md(f"R{i:02d}.md", body)
    credit(f"R{i:02d}_evidence", {}, 0)
    commit(f"R{i:02d}", title, [f, *files])


st(
    1,
    "Lock graph-resident proof and memory economics",
    """Origin132 C10 35dd43f84372b480b11dde79b1f9b65da720988e verified. Select L133/P133 by actual mutation recipes. M/S/G retained. P plain pruning; Z symmetric pruning; C cold graph-directed root probe, W same policy warm cache, L graph descent when pivotal else W. At visits4/12 each <=8 logical proof queries; fresh W124 strict history, B32 physical loop cap+root, same X1, no NN cache. D shadow runs C/W/L at same prefix separately for joint evidence (<=48 logical requests per root); no MCTS mutation. Need distinguish proof kernel calls from reused results and total controller work. Native subagent NOT_RUN; serial direct audit. No full P2 retest.""",
    [D / "checkpoint133.py", D / "SOURCE133.json", D / "theory133.py"],
)
st(
    2,
    "Reconcile proof search with known DAG facts",
    """Origin132 21 reports and48 proposal blocks inventoried, sources pinned; G saved10 rows for67 proof queries, T131 extra queries without gain, F787, null model stronger. Origin121 cache UNKNOWN mechanism and 124 incremental proof kernel reused. Kishimoto AAAI2010 doi:10.1609/aaai.v24i1.7534 (abstract and overestimation discussion; path proof numbers can double-count shared obligations). Kowalski/Doe/Winands IEEE TG17(2025)148–157 doi:10.1109/TG.2024.3403750: PN-MCTS uses proof numbers for selection, solving, readout; no Quartz performance transfer. Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html eventual action-oriented VOC; no imported optimality proof. Hay UAI2012 metalevel choice prior. Exa, SciSpace, Parallel excerpts and official bibliographic pages used; no full-paper theorem claim. Inherited FRG anchors remain, no new book-page read. Legacy repo IT-MCTS explicitly measures overhead, entropy not physical thermodynamics.""",
)
st(
    3,
    "Define exact rule support and debits",
    """Monotone terminal-first free Gomoku7 k4. r=(black mask,white mask,side), history typed key k distinct. Future reachable r' must contain both current colour masks. Under D4 orbit reuse, retain iff some allowed orbit contains both masks (ignore side for containment). Exact value transport only; reject contradictions. E5/T5 local deterministic oracle miss distinct from UNKNOWN interval: the former records a queried classifier returned None. Expansion calls T5 mode10, same scope as mode8 E5 sparse result (Origin113); native graph entry stores immutable classifier observation per materialized child. Warm cache can seed exact derived facts (stronger than tactical classifier, sound), otherwise known local miss only. Never insert hypothetical endpoint. Logical proof requests incl hits <=16/turn; paid fresh classifier calls=logical-hits. Initial classification, table work, cache build, graph scans and propagation not free. Controller changes no empirical N/W.""",
)
st(
    4,
    "Construct graph obligation mutations",
    """For endpoint g in {-1,+1}, n_g=0 if singleton g, INF if g impossible in interval, 1 at unresolved unexpanded leaf, min child n_-g for g=+1 and saturating sum for g=-1 at expanded node. This is a structural scheduling surrogate, not minimum paid work on a transposition graph. Top two unresolved nondominated root arms by visits, goals within interval; score upper headroom (root robust regret decrease if that arm exact at target)/(1+n_g). Positive headroom required; tie root rank then goal order. Follow min branch cost for OR and max outstanding for AND, deterministic key tie. Compute exact hypothetical leaf effect by reverse ancestor closure: if some endpoint reduces root action total width, L uses that leaf (goal sign carried along path), else W warm root. C/W same target/goal selected from current graph; policies may diverge due extra knowledge. Probe caps8 at4/12, each fresh frontier, warm memo seeds current relevant descendants (not old NN stats), all remaining exact proof exported. D common-prefix counterfactuals do not update main sidecar. FEP: information acquisition separated from decision headroom; IIT-inspired shared obligation/conditional coupling, no literal Phi.""",
)
st(
    5,
    "Derive pruning, reverse cone and cache equivalence",
    """For any h extended to h', B_h⊆B_h', W_h⊆W_h'. If neither a fact nor any orbit contains B_h,W_h it cannot contain any later masks; no future lookup possible. Removing whole orbit classes meeting this predicate is semantics-preserving when capacity never binds and no history reset changes root; if full, pruning admits more future exports, may change decisions but never soundness. For graph with rank increasing along edge, interval update I_s=I_s_old intersect [-max?]: explicitly L=max(-U_child), U=max(-L_child). If one leaf interval changes, every node outside reverse reachable ancestor cone has identical recurrence inputs, hence same interval by reverse-topological induction. Inside cone recompute in descending ply, sound nested intersection; result equals full closure. Width and robust regret nonincreasing. Exact leaf endpoint replacements are hypothetical headroom not predicted observations. For pure local classifier, known miss/cache exact identical to original gives identical bounded trace by induction; stronger derived singleton may change trace but encloses true value. In W use both, distinguish direct tag vs derived fact, account actual fresh calls. One graph node shared via two paths yields min/sum count2 vs distinct leaf1. Debits vector (NN rows, fresh proof queries, CPU ms, logical requests), cap-normalized signed proof credit (b-a)/16 distinguishes 1 and16 against zero, fixed cap not physical price. Gibbs proposal multiplier exp(clipped family utility/scale), not posterior best probability. Wolfram verified nested-width inequality.""",
)
st(
    6,
    "Audit scope and failure modes",
    """Complete legal graph support verified by existing Controller. Nodes with known miss may be later exact from graph; warm seed prioritizes exact sound value. Unknown cache must never erase contradictory proven value; duplicate ordered rule keys with stronger exact merge, exact conflicts assert. Do not seed root scalar from cache for final decision. Warm frontier forced-block pruning retains proof kernel semantics, known miss only when E5/T5 tag None; Python independent oracle validates each queried key. Native session prune only after shared pre-engine root certificate (later noncert prunes all obsolete), not changing old modes. C/W/L headroom policy not calibrated expected gain; no unconditional performance guarantee. Full closure vs cone mathematical check. Cap normalizer tied to 16 physical proof queries per own move; shadow/diagnostic uncredited; CPU on shared host measured separately.""",
)
with (D / "THEORY133.json").open("w") as o:
    subprocess.run([sys.executable, str(D / "math133.py")], stdout=o, check=True)
st(
    7,
    "Execute exact finite closure and pruning checks",
    """Exact finite disjoint coloured mask containment, monotone successor impossibility, shared DAG closure and reverse-cone endpoint refinements, cap-normalized debit. Independent complete 4-leaf interval fixture, no extrapolation to population or runtime performance.""",
    [D / "math133.py", D / "THEORY133.json"],
)
st(
    8,
    "Admit executable variants",
    """M/P plain pruning, S/Z symmetry pruning, C/W cold/cache control, L/W descent ablation, L/P combined (secondary), L/G132 direct prior comparator secondary. Use 4 dev,12 arena,6 transfer? no new training; 6 timing and8 shadow families. Same model and logical query budget, not same realized debit. No score tuning. P primary semantic parity unless capacity binds, record occupancy; W pure cache miss and stronger proof reuse separate counters. D source of per-probe runtime/debit regression diagnostic only; no online learned cost model until it beats null.""",
)
st(
    9,
    "Freeze math-code and evidence contracts",
    """Separate module graph133.rs? implementation inside proof130 for private Entry/Controller, public helpers for exact containment. Record each pruning removal/source, memory counts, alias counts. Per-probe selected root action, goals, path, need, hypothetical effect, seed keys and values on lookup, proof work, actual intervals, paid/logical, elapsed, root before/after. Python reference recompute min/sum, hypothetical closure and replay bounded proof using independently constructed graph cache. All selected proof data can be recomputed from actual paths, no synthetic visits. New harness v3 separate proposal key, cohort includes evaluator and budget, same family one primary contrast; debit signed/cap, no CPU credit in shared regime, preserve v2 immutable. Stage snapshots every stage.""",
)
st(
    10,
    "Close theory handoff",
    """Derived rule reachability pruning, DAG cone closure and calibrated-referent distinction. R7 finite checks passed. Implement and measure actual graph proof reuse rather than inflate repeat statistics. Original P1 posterior regret not solved, P2 unchanged, P3 independent GM controller and P4 measured costs protected. No automatic Origin134.""",
)
