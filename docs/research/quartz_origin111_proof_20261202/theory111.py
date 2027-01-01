from checkpoint111 import *
import random, collections as C, gzip
from proof_math111 import *


def main():
    assert git("rev-parse", "HEAD") == BASE
    assert (
        git(
            "ls-remote", "origin", "refs/heads/research/quartz-p2-native-20261201"
        ).split()[0]
        == BASE
    )
    src = dict(
        base=BASE,
        tree=git("rev-parse", "HEAD^{tree}"),
        origin110=git("rev-parse", "research/quartz-origin110-sequential-20261201"),
        foundry=git("rev-parse", "origin/agent/local-experiment-foundry"),
        original_blobs={},
        inputs={},
    )
    for p in [
        "15f3a198:docs/QUARTZ_THEORY.md",
        "3bcaa435:docs/legacy/mcts_study/tai-omoknuni-prd.md",
        "7241ad0c:docs/THESIS.md",
    ]:
        src["original_blobs"][p] = hashlib.sha256(
            subprocess.check_output(["git", "show", p], cwd=ROOT)
        ).hexdigest()
    for f in [
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2D / "MATHHARNESS_P2.json",
        P2D / "THEORY.md",
        P2D / "RESULTS.md",
        P110 / "MATHHARNESS110.json",
        P2 / "results_p2/exit/exit1.pt",
        P2 / "target_m1/release/mcts_demo",
    ]:
        src["inputs"][str(f)] = sha(f)
    assert (
        src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
        == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
    )
    assert (
        src["inputs"][str(P2 / "target_m1/release/mcts_demo")]
        == read(P2D / "PREREG_HELDOUT.json")["runtime"]["binary_sha256"]
    )
    write(D / "SOURCE111.json", src)
    w = read(P110 / "MATHHARNESS110.json")
    p2 = read(P2D / "MATHHARNESS_P2.json")
    old = w["seq110_proposal"]["masses"]
    b = w["bank"]
    n2 = next(
        x["mass"] for x in p2["next_mutation_proposals"] if x["id"].startswith("N2_")
    )
    w["p2_ledger_identity"] = sha(P2D / "MATHHARNESS_P2.json")
    w["p2_operator_evidence"] = p2["operators"]
    w["seq111_proposal"] = dict(
        masses={
            "C3LI": 1.0,
            "F2": b["GUARD_REUSE"] / 1024,
            "F3": b["SHORT"] / 1024 * (1 + n2),
            "F5": b["PAID_ALL"] / 1024 * (1 + n2),
            "M5": b["INTERACTION"] / 1024 * (1 + n2) * old["KG2"] / 2.516231147391741,
        },
        evidence_ids=[],
        scope="native P2 evidence and Origin110 component hypotheses; weights proposal only; vector evidence retained",
    )
    write(D / "MATHHARNESS111.json", w)
    f = md(
        "R01_CONTRACT.md",
        """P2 native branch is new authority; Origin110 and P2 diverged, no mechanical merge. P2 EXIT1 passed 600 games on 300 heldout openings (cost .484, ub .49991, score .5533, lb .52667), not generalized. New scoped N2: exact graph proof on unrestricted Gomoku 7x7 four-in-row; same C3LI engine, compare fast2 equivalent kernel, extra 3-ply, fixed vs selective 5-ply forcing search, equal per-state cap. Fresh CPU paired pilot, no renewed P2 confirmation. N1 training separate: previous CPU run took 2110s; existing models diagnostic only. Same evaluator, same budget. No native delegation exposed, serial fallback.""",
    )
    commit(
        "R01",
        "Lock P2 native authority and same-backend proof selection question",
        [f, D / "SOURCE111.json", D / "checkpoint111.py", D / "theory111.py"],
    )
    f = md(
        "R02_LITERATURE.md",
        """Allis, van den Herik & Huntjens, Go-Moku solved by new search techniques (1993), AAAI FS-93-02, pp1-9, threat-space search §4: reduce forcing attack/defense search, incomplete until further proofs. https://research.tilburguniversity.edu/en/publications/go-moku-solved-by-new-search-techniques/ ; Winands/Bjornsson/Saito, MCTS-Solver (2008), §4.1–4.3, DOI 10.1007/978-3-540-87608-3_3, https://staff.ru.is/yngvi/pdf/WinandsBS08.pdf: solved values propagated through tree; here only exact leaf substitution, not full solver propagation. Baier/Winands (2015), 10.1109/TCIAIG.2014.2366555, shallow minimax hybrids in selection/expansion/rollout/backup; domain dependence. Sezener/Dayan (2020), https://proceedings.mlr.press/v124/sezener20a.html, dynamic VOC accounts for future computation; their asymptotic result not transferred. PN-MCTS 10.1109/TG.2024.3403750 motivates proof allocation but is not our algorithm. Exa, SciSpace, Parallel and primary metadata/abstracts used; no priority claim. Reuse P2 exact decided-leaf and Origin110 optional costly action: replace blind calculation with proof candidate selection, not an additional gate after paid search.""",
    )
    commit(
        "R02", "Connect threat-space, MCTS solver and dynamic VOC primary sources", [f]
    )
    f = md(
        "R03_DOMAIN.md",
        """Nonterminal unrestricted placement game, fixed board and k, monotone own stones, no capture, no forbidden move. Production specialization only Gomoku size7 win_len4; 88 length-4 windows. Board bitsets A,B disjoint; current mover A. Terminal states handled by old engine before proof. W_A union of empty vertices of windows with k-1 own and no opposing stones. Pair graph G_A: two empty vertices of any window with k-2 own and no opponent. Triple T_A: 3 empties in any window with k-3 own, no opponent. Deduplicate vertices/edges; multiple windows same completion cell are NOT independent threats. Negamax exact +/-1 only; unknown != draw. Budget four extra forcing-continuation profiles per nonterminal child, with one mandatory-block opponent check separate and reported. Fixed and selective share proof backend; no game-specific assumption outside guarded 7x7 domain.""",
    )
    commit("R03", "Fix monotone placement and distinct-threat graph assumptions", [f])
    rng = random.Random(11120261202)
    m = w["seq111_proposal"]["masses"].copy()
    order = []
    while m:
        a = rng.choices(list(m), weights=list(m.values()))[0]
        order.append(a)
        del m[a]
    write(
        D / "MUTATIONS111.json",
        dict(
            order=order,
            seed=11120261202,
            variants={
                "C3LI": "frozen exact leaf baseline",
                "F2": "fast equivalent 2-ply graph",
                "F3": "all 3-ply direct forks",
                "F5": "fixed lexicographic forcing continuation cap4",
                "M5": "screen/rank same continuation cap4",
            },
            scope="all feasible finite variants, weight determines candidate exploration order, not data mining",
        ),
    )
    f = md(
        "R04_CANDIDATES.md",
        """Given no W_A, W_B empty or singleton, allowed A-moves are all empties if W_B empty else that unique blocking cell. A move with >=2 distinct pair graph neighbors wins in <=3 plies. For exactly one neighbor r, force opponent response r (if opponent doesn't play r and has no immediate win, A wins next). Recompute profile at (A+m,B+r) and look for immediate or 3-ply win. If unique forced block m leads to opponent 3-ply win, certify loss <=4. Fixed F5 lexicographic cap4. M5 screen with potential-fork bound; rank descending structural potential, tie lowest square. Both use same exact continuation check. F2/F3 ablations isolate algebraic acceleration vs extra proof vs allocation. Reuse Origin110 complementary sampling as complementary threat intersections, no extra uncertainty knob.""",
    )
    commit(
        "R04",
        "Construct fixed and selective proof-action mutations with shared backend",
        [f, D / "MUTATIONS111.json"],
    )
    f = md(
        "R05_THEORY.md",
        """# Exact graph and budgeted proof
1. On a nonterminal board W_A is exactly the immediate winning set: every newly completed k-window contains the played square and k-1 own stones; conversely a window proves a win. If W_A is nonempty V=+1. Otherwise |W_B|>=2 implies V=-1 because each A placement removes at most one distinct opponent completion and cannot create a B completion. If |W_B|=1, all other A moves lose next, so block is necessary. Board-full draw cannot occur with two distinct empty threats.
2. If W_A empty and a legal m removes all W_B, the new own winning set is exactly N_A(m) of pair graph: each new completion window has two empty cells m,r before move. B immediate winning set cannot grow. With >=2 neighbors, every nonterminal B reply can eliminate at most one, so A wins within 3 plies. Conversely a forced win within 3 with no immediate win requires >=2 distinct winning cells after m, since B may block a singleton. No claim for capture/forbidden rules.
3. If N_A(m)={r}, after m opponent must play r to avoid immediate defeat, and has no own immediate win by admissibility. If profile at A+m,B+r proves +1 in <=3, initial m wins within <=5. Unknown remains unknown, not loss. If |W_B|=1 and after blocking m the opponent has a <=3 win, all A moves lose <=4. These are sufficient, not exhaustive depth5 minimax.
4. Graph update: for each surviving x != m,r, N'_A(x) = (N_A(x) minus {m,r}) union neighbors supplied by own triple windows containing m and x but not r, with third remaining vertex y. Windows containing r blocked; windows formerly pairs containing m become single threat r and blocked in singleton case; untouched pairs survive. Thus if there is no residual vertex degree>=2 in original pair graph after removing m,r and no admissible triple containing m without r, no new fork exists. With singleton threat r blocked, W'_A empty; no <=3 win possible through this candidate. Define nonnegative potential score S_m = count residual old fork vertices + 2*count new pair windows (duplicates only inflate); S_m=0 is an exact exclusion; S_m>0 is only a heuristic priority. Opponent immediate set after r = N_B(r) minus m (old W_B was absent or blocked). This provides an additional exact feature for future refinement.
5. Under identical uncapped candidate set and deterministic exact checks, screening is answer-preserving; with cap4 order can change coverage (not equivalence). Under equal verification cost, optimal ordering of independent Bernoulli witness events is decreasing p_i (exchange proof: expected number of two checks p-dependent, first order saves p_i-p_j). With costs c_i>0, order p_i/c_i by adjacent exchange c_i+(1-p_i)c_j vs c_j+(1-p_j)c_i. For correlated events use conditional probabilities and Bellman; no independence assertion for actual game. Structural score is a testable surrogate only. M5 ranks by S, not learned p, with a hard exclusion.
6. Information: branch proof signal changes available action-value interval from [-1,1] to singleton; exact proof cannot increase minimax uncertainty on its branch. Joint evidence from intersecting window pairs is not equivalent to isolated window counts; duplicate threats are idempotent. FEP analogy expected decision risk vs acquisition cost, IIT analogy distinct integrated interactions; not literal FEP/Phi. Gibbs p(c) proportional exp(beta*S_c) with zero-support exclusions, argmax zero-temperature deterministic ranking. MathHarness proposal weights do not enter runtime.
7. The P2 pseudo-terminal engine averages values, not full MCTS-Solver bound propagation. A proof substitute can change choices even when all proofs correct. Consequently only paired native arena establishes empirical utility, exact F2 parity is separate.""",
    )
    commit(
        "R05",
        "Derive exact threat graph, forcing chain, safe screen and cost order",
        [f, D / "proof_math111.py"],
    )
    f = md(
        "R06_SCOPE.md",
        """Adversarial checks: two duplicate windows sharing same missing square are ONE threat; singleton opponent threat may be blocked but does not prove forced win; unknown cannot be backed up as draw/loss; terminal draw and early game handled; next forced reply cannot be an opponent immediate win by allowed condition; third-window augmentation must remove blocked r. Same-game exact F2 expected equivalent to original decided_value, compare actual Rust and deterministic receipt. Cap4 ordering lacks monotone improvement guarantee. M5 screen may waste CPU: measure CPU and actual profiles. P2 heldout remains historical evidence, never used as new test. Wolfram finite boolean inequality returned True,True with symbolic warning; primary exact checks independent.""",
    )
    commit(
        "R06",
        "Check adversarial boundary, duplicate-threat and finite-budget failure modes",
        [f],
    )
    subprocess.run(
        [sys.executable, str(D / "proof_math111.py")],
        check=True,
        stdout=(D / "THEORY_CHECK111.json").open("w"),
    )
    f = md(
        "R07_CHECK.md",
        """Exhaustive reachable 3x3 k3 states, independent complete negamax validates every claimed value (not merely self-consistency); uncapped F5/M5 exact certificate parity. 1100 random reachable 7x7 k4 states validate graph transition identity against full profile recomputation, uncapped parity, actual bounded candidate yield. Exact counts in THEORY_CHECK111.json; small game not evidence of strength.""",
    )
    commit(
        "R07",
        "Execute exhaustive small-game minimax and random graph transition checks",
        [f, D / "THEORY_CHECK111.json"],
    )
    # Prior actual outcomes: locked heldout primary, reconstruct root boards and proof headroom, not new strength.
    q = P2D / "evidence/heldout/C3LI_64__vs__A1_64.jsonl.gz"
    ct = C.Counter()
    witness = []
    for line in gzip.open(q, "rt"):
        g = json.loads(line)
        if len(witness) >= 200:
            break
        h = list(map(int, g["opening_id"].split("_")[1:]))
        a = b = 0
        for j, m in enumerate(h):
            if j % 2 == 0:
                a |= 1 << m
            else:
                b |= 1 << m
        for r in g["moves"]:
            if r.get("illegal"):
                break
            p = profile(a, b)
            vs = {k: solve(a, b, mode=k)[0] for k in ("F2", "F3", "F5", "M5")}
            for k, v in vs.items():
                ct[k] += v is not None
            ct["states"] += 1
            if vs["M5"] is not None and vs["F2"] is None:
                witness.append([a, b, vs])
            a, b = b, a | (1 << r["best"])
    write(
        D / "HISTORICAL111.json",
        dict(
            source=sha(q),
            counts=dict(ct),
            witness_count=len(witness),
            witnesses=witness[:20],
            scope="historical observed roots, descriptive reachability not causal game effect; capped scan until 200 new proof states or full file",
        ),
    )
    f = md(
        "R08_DECISION.md",
        """Adopt exact graph as F2/F3; F5 and M5 as bounded sufficient proof policies. Historical roots reconstructed from actual EXIT1 heldout records for reachability only. No fitting to old heldout game outcomes. Exact scope and candidate priority retained. N1 independent model training not attempted in this bounded cycle; include frozen model 101 as diagnostic regime if resources allow, not independent retraining.""",
    )
    commit(
        "R08",
        "Recover historical actual root proof opportunities without outcome reuse",
        [f, D / "HISTORICAL111.json"],
    )
    f = md(
        "R09_HANDOFF.md",
        """Implement one native optional flag family in P2 engine: bit32 F2, bit64 F3, bit128 F5, bit256 M5, combined with base23. Only active with INTERNAL, Gomoku7 k4 specialization, default exact original. Use same backend for all new modes, atomic counts of profiles, candidates, screens and certificates per request. Fixed and M5 same continuation cap4; model-specific adaptive choice is limited to proof branches. Compare direct head-to-head against C3LI and F5, measure physical NN rows and CPU. Same old MCTS selection, root lock, NN model and visits. TDD native test against old missing proof telemetry before edits.""",
    )
    commit(
        "R09", "Map exact proof graph and selective actions to native TT expansion", [f]
    )
    f = md(
        "R10_HANDOFF.md",
        """R01-R10 completed scoped theory; next C01-C10. No global novelty or P2 generalization claimed. Preserve P2 and Origin110 lineages and weights, independent fresh pilot. Focused Rust tests must compare F2 to original, verify certificates and graph identities, then actual engine test. Use existing CPU env, 2–3 workers, no broad training or unrelated job changes.""",
    )
    commit("R10", "Close theory and hand off exact native proof controller", [f])


if __name__ == "__main__":
    main()
