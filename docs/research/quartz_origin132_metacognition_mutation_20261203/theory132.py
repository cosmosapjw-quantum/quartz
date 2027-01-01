from checkpoint132 import *

notes = [
    (
        "R02",
        "Reuse primary sources and archive",
        "Read 21 native Origin111–131 reports and sibling 109/110 when available, all inherited proposal blocks; retain source digests. FRG Quartz pp18–21 coherent (observation,debit) rows, conditional Bellman; pp13–16 typed rule symmetry; Foundations pp104–109 controlled quotients/occupancy defects; pp61–63 marginal drift. Hay et al UAI2012 https://proceedings.mlr.press/r10/hay12a.html metalevel computations; Sezener/Dayan UAI2020 https://proceedings.mlr.press/v124/sezener20a.html static/dynamic VOC (SciSpace abstract); PN-MCTS IEEE TG 2025 DOI 10.1109/TG.2024.3403750 (publisher abstract: selection, solver and readout); Xu et al SATzilla doi:10.1613/jair.2490 empirical hardness & censored runtimes (Exa); Bayes DistNet AAAI2021 https://ojs.aaai.org/index.php/AAAI/article/view/17473 (Parallel excerpt). Friston et al doi:10.1080/17588928.2015.1020053 epistemic/extrinsic distinction. No novelty assertion. Source coverage is abstracts/excerpts, not full theorem extraction.",
    ),
    (
        "R03",
        "Correct the stochastic referent",
        "At fixed prefix x and operation c=(rank, child goal, q=16), observed Y_c=(sound child interval, actual query debit). P(target within q | x,c) is not P(V=target | x). Unresolved is right-censored if work remains; exhaustion is distinct; opposite result is competing outcome, not a target proof. Reconstruct true joint rows by running every supported rank/goal at the same native prefix without changing MCTS. No using selected-only archive as counterfactual. Same evaluator and game family; group dependent roots by family. D4 invariance only rule state and WDL, not empirical PUCT.",
    ),
    (
        "R04",
        "Mutation of preserved mechanisms",
        "M parent; S=D4 exact proof memory with source-key provenance, no neural sharing; G=one-step empirical proof-outcome model with STOP; T=conditional two-step distinct-rank joint purchase; F=forced two probes as cost control. Use top two viable unknown arms, two goal signs each, at prefix four NN visits. Reuse run124 bounded incremental proof; no fake empirical visits. Reuse Origin109 pricing, 110 nonmyopic, 119/120 obligations, 124 exact proof, 127 typed identity, 130 decision witness, 131 positive M. Preserve H/FEP info diagnostics, not use entropy alone for purchase. Evidence bank retained.",
    ),
    (
        "R05",
        "Derive conditional two-step value and relevance",
        "Let r(I)=min_a max(0,max_{b!=a}u_b-l_a). It is nonincreasing under sound interval intersection. With at least two arms, let U1,U2 be top two upper endpoints with multiplicity: rival max is U2 for any arm with u=U1 and U1 otherwise. This yields exact linear scan r. Let theta be a coherent row of observations y_i=(I_i',d_i) for four possible probes. All probes start fresh on distinct root children; no cross-probe internal state. g_i(theta)=r(I)-r(I meet y_i)-lambda d_i. g_ij includes both debits and both meets. J1=max(0,max_i E g_i); J2=max(0,max_i sum_y P(y) max(E[g_i|y],max_{j distinct rank} E[g_ij|y])). Law includes paid debit; observations group rows rather than resample marginals. J2>=J1 by STOP. First proof can end exact decision; then no second purchase. Hard debit 16 each, 32 total. Exact on finite empirical law, not population calibration or actual continuation utility. FEP-style epistemic curiosity can be added only as separately priced diagnostic; IIT-style complementarity C=J2-J1 is task-specific interaction not Phi.",
    ),
    (
        "R06",
        "Discriminate projection and proof memory assumptions",
        "D4 maps legal moves and winning segments bijectively; terminal-first negamax induction preserves WDL in free k4; canonical rule-key proof scalar can transfer to equivalent child with local root witness, never root-only scalar shortcut. Rotations may change NN tensor and policy; do not cache NN. Probe outcomes from two disjoint child searches deterministic given board and bounded goal; actual hard feasibility is query count not CPU. Partial bounds intersect rather than overwrite; contradiction fails closed. Model STOP means stop buying proofs, resume PUCT; r is robust interval objective at prefix, not downstream payoff. Candidate selection on empirical law can overfit; family-heldout prediction and arena needed. Wolfram max inclusion verified; exact independent enumeration next.",
    ),
    (
        "R07",
        "Exact finite policy and symmetry checks",
        "Run math132.py: independent enumerated contingent policies versus conditional recursion, exact rational complementary gain witnesses, fast vs direct regret, all 8 D4 window automorphisms.",
    ),
    (
        "R08",
        "Select finite model and constrained mutations",
        "Use matching top-two interval codes, coarse occupancy and viable-count class; family-balanced row weights. Min 4 distinct training families per context; min 2 for conditional second branch, otherwise STOP. Priors remain proposal masses not posteriors. Cost price fixed 1/64 signed utility per proof query; include no positive-margin fallback. Class support not true conditional law. Fit only train shadow panel; test on frozen held-out shadow families and arena. Model table compile-time from measured rows, not a generated solver oracle.",
    ),
    (
        "R09",
        "Connect equations to native algorithm",
        "At four completed visits, rank unknown non-dominated actions by visit count/index. Shadow mode samples both signs on each of two arms with independent native Frontier119, logs raw bounds, actual cost, remaining obligations and complete trace. No mutation of tree. Runtime G/T choose action from frozen family-weighted panel; after actual result, apply sound meet to proof sidecar only; conditional second choice uses actual result/debit and same rows, distinct rank; stop on certified decision or unsupported. S uses rule-key orbit aliases precomputed on export with canonical source; retains exact only. Separate proof query ledger from NN. F forced pair comparator.",
    ),
    (
        "R10",
        "Close theory with implementation contract",
        "R math and provenance saved; open proof success transfer/population law, non-minimax payoff, CPU economics and genuine nonmyopic advantage. No inherited evidence recredit; new mutation harness maintains family IDs, role, semantic cohort and content hashes, cost/quality vector, zero-credit neutral stages. Historical proposals from all accessible lineages used for provenance and component selection; not exhaustive rerun. User-requested 20 stage sequence continues C1–C10; original P2 unchanged.",
    ),
]
for stage, title, body in notes:
    files = [md(stage + ".md", "# " + stage + " — " + title + "\n" + body)]
    if stage == "R02":
        subprocess.run([sys.executable, str(D / "history132.py")], check=True)
        files.extend([D / "history132.py", D / "HISTORY132.json"])
    if stage == "R07":
        out = subprocess.check_output(
            [sys.executable, str(D / "math132.py")], text=True
        )
        (D / "THEORY132.json").write_text(out)
        print(out, flush=True)
        files.extend([D / "math132.py", D / "THEORY132.json"])
    if stage == "R10":
        files.append(Path(__file__))
    credit(stage + "_evidence", {}, 0)
    commit(stage, title, files)
