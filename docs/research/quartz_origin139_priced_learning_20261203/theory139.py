from checkpoint139 import *
from fractions import Fraction as F
from itertools import product
import random, math

prev = ROOT / "docs/research/quartz_origin138_heterogeneous_metacontrol_20261203"


def init():
    w = read(D / "MATHHARNESS139.json")
    o = w["seq138_proposal"]["masses"]
    w["seq139_proposal"] = dict(
        masses={
            "B": o["B"],
            "S": o["S"],
            "T": o["T"],
            "M": o["M"],
            "F": o["S"],
            "J": o["M"],
            "L": o["M"],
            "Distill": o["Z"],
            "R": o["R"],
            "K": o["K"],
            "Q": o["Q"],
            "Z": o["Z"],
        },
        credited={},
        events=[],
        scope="signed domain-balanced measured search cost/quality and paired actual neural learning evidence; proposal mass not probability",
    )
    write(D / "MATHHARNESS139.json", w)


def inventory():
    e = read(prev / "ENGINES138.json")
    a = ROOT.parent / "quartz_multigame_assets_20261130"
    for name, path in {
        "stockfish": a / "unpacked/usr/games/stockfish",
        "gnugo": a / "unpacked/usr/games/gnugo",
        "mohex": a / "mohex-build/src/mohex/mohex",
        "open_spiel": a / "venv/bin/python",
        "open_spiel_wheel": next((a / "wheels").glob("open_spiel*.whl")),
        "x1_model": Path(read(prev / "PLAN138.json")["model"]),
    }.items():
        assert path.is_file()
        e["external"][name] = dict(
            path=str(path), bytes=path.stat().st_size, sha256=sha(path)
        )
    for k, x in e["external"].items():
        assert sha(x["path"]) == x["sha256"]
    e["lanes"] = e["native_configs"] + ["gravity_connect4", "rapfi15", "go5_cn", "hex5"]
    e["scope"] = (
        "23 configurations: previous 21 plus historical Go5 and Hex5, all native state adapters including new Hex5; stockfish/gnugo/mohex finite-budget reference; C4 exact; Rapfi real NNUE; X1 specialized regression and independently supplied model; OpenSpiel independent rule check. Local PyTorch CPU. No KataGo located. Neural checkpoints trained per configuration."
    )
    write(D / "ENGINES139.json", e)


def checks():
    ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
    n = 0
    proj = 0
    zero = 0

    def old(bs):
        return next(
            (
                i
                for i, (l, u) in enumerate(bs)
                if l >= max([-1] + [v for j, (k, v) in enumerate(bs) if j != i])
            ),
            None,
        )

    def new(bs):
        if not bs:
            return None
        top = max(u for l, u in bs)
        count = sum(u == top for l, u in bs)
        second = max([-1] + [u for l, u in bs if u < top])
        return next(
            (
                i
                for i, (l, u) in enumerate(bs)
                if l >= (second if u == top and count == 1 else top)
            ),
            None,
        )

    for k in range(5):
        for bs in product(ints, repeat=k):
            assert old(bs) == new(bs)
            n += 1
            if not bs:
                continue
            lb = max(l for l, u in bs)
            keep = [i for i, (l, u) in enumerate(bs) if u >= lb]
            for vs in product(*(range(l, u + 1) for l, u in bs)):
                assert all(vs[i] < max(vs) for i in range(k) if i not in keep)
                # Redistribute removed mass to certified lower-bound maximizer, not arbitrary survivor.
                anchor = next(i for i, (l, u) in enumerate(bs) if l == lb)
                p = [F(i + 1, k * (k + 1) // 2) for i in range(k)]
                q = p.copy()
                mass = sum(q[i] for i in range(k) if i not in keep)
                for i in range(k):
                    if i not in keep:
                        q[i] = F(0)
                q[anchor] += mass
                d = sum((a - b) * v for a, b, v in zip(q, p, vs))
                assert sum(q) == 1 and d >= 0
                proj += 1
                zero += d == 0
    # Stable filtering: identical order of eligible subsequence under arbitrary rank/ties.
    r = random.Random(139)
    order = 0
    for _ in range(5000):
        a = [
            (r.randrange(4), r.randrange(5), i, r.randrange(2))
            for i in range(r.randrange(1, 64))
        ]
        key = lambda x: (-x[0], x[1], x[2])
        assert [x for x in sorted(a, key=key) if x[3]] == sorted(
            [x for x in a if x[3]], key=key
        )
        order += 1
    write(
        D / "THEORY139.json",
        dict(
            linear_witness_cases=n,
            projection_value_completions=proj,
            zero_gain_cases=zero,
            sparse_order_cases=order,
            scope="finite exact rational checks; projection theorem holds at teacher state, not after function approximation",
        ),
    )


if __name__ == "__main__":
    init()
    inventory()
    p = read(prev / "REPORT138.json")
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
        )
    }
    anchors["historical_multigame"] = git(
        "rev-parse", "research/quartz-multigame-decomp-20261130"
    )
    write(
        D / "DRIFT139.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                x: sha(prev / x)
                for x in (
                    "REPORT138.json",
                    "AUDIT138.json",
                    "NEXT138.md",
                    "MATHHARNESS138.json",
                )
            },
            findings=[
                "138 generic M 3063 vs3091 evaluator calls but 438.9 vs289.3 ms thread CPU. P->T proof debit lower without whole cost advantage. Keep direct and leaf Z positives only as reproduction evidence.",
                "Original P1 maximize expected decision-loss reduction per compute; now cost-calibrated candidate selector and teacher target augmentation are separate channels. P2 A1 >=30% NN/move at noninferior play remains locked; generic visits/learning not substitute. P3 GM signatures predicted not trained, P4 actual wall/thread and generation cost.",
                "Historical multigame branch and assets recover Stockfish/GNU Go/MoHex/OpenSpiel missed by PATH-only 138. Preserve all previous 21 + Go5/Hex5. External engines finite references unless exact solver. Same evaluator within search arms.",
                "No proof as fake empirical visit. Full-history exact identity. Statistical physics as adaptive Gibbs weighting and cost budget, not literal entropy or consciousness. Native subagent NOT_RUN.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover original objective and all engine assets",
            "Original what/when separate controller, P1-P4 unchanged. 138 weak savings and high CPU. New scope F indexed observed scan, J indexed resident purchase, L cost-aware skip via calibration selector; learning target arm baseline vs certificate-corrected on same native roots and equal initialization/steps. CPU available, no GPU. ENGINES139 binds all 23 lanes and external assets. K permanent Entry and true notification deferred.",
        ),
        (
            "R02",
            "Bind source math and training precedent",
            "Danihelka et al. Policy Improvement by Planning with Gumbel https://scispace.com/papers/p-olicy-improvement-by-planning-with-g-umbel-ls03fus9 (few-visit empirical targets not guaranteed improvement; their sampled policy improvement not our proof projection). https://discovery.ucl.ac.uk/id/eprint/10167022 sec2.7-2.8 visit teacher KL; sec5 Gumbel same-noise guarantee. Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html dynamic computation value depends on eventual action. https://arxiv.org/html/2411.07171 anytime sequential halving variable game performance, motivate per-state routing. MCTS-Solver prior exact truth separate N/W. Previous 138 and earlier multigame raw evidence retained.",
        ),
        (
            "R03",
            "Define two disjoint scientific outcomes",
            "Search cost: same state,evaluator,cap; paired root decisions and certificate bounds plus measured wall/thread CPU. Learning: state x, legal A, p empirical B visits normalized (zero visits fallback same certified best), interval [L,U] from J, exact root value only if max L=max U. Target correction independent of MCTS empirical visits. No heldout oracle labels in training; higher budget B128 is proxy, exact TTT/C4 and external finite teacher labels separate.",
        ),
        (
            "R04",
            "Construct sparse index and learning mutations",
            "F=S and J=M using one edge map per node, stable filtered eligible order and O(n) witness; avoid quadratic hint searches, only safe legal children, preserve logical work and cap. L chooses B/F/J using frozen measured calibration latency and quality; not a new universal optimality theorem. Distill moves mass from strictly dominated actions (U_i<max L) to highest L action, not arbitrary survivor; when certified optimum witness exists, may move remaining nonoptimal-uncertain mass to witness only under exact value bound; use dominance-only plus certified onehot as explicit target rule with pointwise guarantee. Keep labels separate from visits. Train per lane 32-hidden tiny policy/value net with two matched seeds, identical state features, optim/batches/steps; heldout B128 targets and native inference.",
        ),
        (
            "R05",
            "Prove teacher improvement and linear witness",
            "Set b=argmax L, D={a:U_a<L_b}. q_i=0 for D, q_b=p_b+sum_D p, else q=p. For any compatible v, (q-p)·v=sum_D p_i(v_b-v_i)>=sum_D p_i(L_b-U_i)>0 if positive removed mass. If root witness, onehot witness also never worsens value. This does not guarantee student generalization or finite MCTS policy. KL projection conditioning onto arbitrary surviving set does NOT generally guarantee improvement; counterexample survivors low and high with very different probabilities. Cross-entropy gradient q-p affects exact targets, no fake observations. Linear witness using largest upper, multiplicity, second distinct maximum gives identical earliest witness.",
        ),
        (
            "R06",
            "Prove sparse semantics and cost selection limits",
            "Filtering before stable ordering equals filtering afterward for fixed rank/index and eligibility; full legal cardinality still required for loss/draw; exact facts monotone during each call, but sibling facts not applicable to different full histories. No TT hash cert. Index memory/time can dominate low branching; benchmark paired order reversals. Pre-measure wall/eval equivalent conversion on calibration and freeze policy, not posthoc objective; choose candidate only if measured improvement and no worse shared bound regret, otherwise B. FEP-inspired decision value vs epistemic support; no biological claim. IIT-inspired authentic memory overlap preserved; no literal Phi. Wolfram inequality check and rational checks.",
        ),
        (
            "R07",
            "Execute exact finite checks",
            "THEORY139.json: exhaustive linear witness equivalence, compatible-value teacher dominance and stable sparse order checks. Counted domain finite, not learned policy theorem.",
        ),
        (
            "R08",
            "Freeze learning and generalization contracts",
            "All 23 lanes train from native actual paired search; 32 independent training history seeds and 12 test seeds, two optimizer seeds; same MLP initialization, legal masks, optimizer schedule, baseline vs dominance/witness teacher, identical input states. Separate fresh calibration/holdout roots and longer capped actual arena. External teacher comparisons at legal heldout roots only; censored nonterminal not draws. Separate Stockfish/GnuGo/MoHex finite-budget recommendations and exact oracle. No heldout labels in model training. Train policy and bounded value loss, report target differences and validation not assume gains.",
        ),
        (
            "R09",
            "Bind math to implementation",
            "Use native MctsEngine, copy 138 research CLI with no default change; new module index implementation and Hex adapter, native state feature hash and policy/value head, export float weights to Rust evaluator and test inference parity. Independent Python exact/oracle and receipt audit; use actual trained evaluator in paired native bounded game or root comparisons. Local CPU budget bounded; no forced network installation.",
        ),
        (
            "R10",
            "Close and handoff",
            "Complete selected theory stages with actual source, derivation and checks; C stages implement and run. Technical candidate not promote without measured costs, train result not promote without heldout. Native reviewer unavailable; independent numerical and protocol checks instead. Permanent cache removal and full Bayesian posterior remain open.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        files = [md(st + ".md", body)]
        if st == "R01":
            files += [
                D / "checkpoint139.py",
                D / "theory139.py",
                D / "ENGINES139.json",
                D / "DRIFT139.json",
            ]
        if st == "R07":
            files += [D / "THEORY139.json"]
        commit(st, title, files)
