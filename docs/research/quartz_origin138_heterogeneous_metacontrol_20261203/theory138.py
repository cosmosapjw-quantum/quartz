from checkpoint138 import *
from fractions import Fraction as F
import itertools, random, statistics


def init():
    w = read(D / "MATHHARNESS138.json")
    o = w["seq137_proposal"]["masses"]
    w["seq138_proposal"] = dict(
        masses={
            "B": o["B"],
            "S": o["N"],
            "P": o["L10"],
            "T": o["T"],
            "R": o["Resident"],
            "M": o["M0300"],
            "Z": o["M0300"],
            "N": o["N"],
            "K": o["K"],
            "Q": o["Q"],
        },
        events=[],
        credited={},
        scope="game-family-balanced typed evidence; native generic proof, full-history memory and separate specialized lane; not posterior strength",
    )
    write(D / "MATHHARNESS138.json", w)


def inventory():
    paths = ROOT.parent / "quartz_external_engines_20261120"
    r = ROOT.parent / "rapfi_250615_quartz_bridge_build_20261125/pbrain-rapfi"
    nn = paths / "rapfi_release_250615/unpacked/mix9svqfreestyle_bsmix.bin.lz4"
    c4 = paths / "pascalpons_connect4/c4solver"
    book = paths / "pascalpons_connect4/7x6_small.book"
    files = [r, nn, c4, book]
    assert all(x.is_file() for x in files)
    games = [
        "tictactoe",
        "gomoku7",
        "gomoku9",
        "gomoku15_free",
        "gomoku15_std",
        "gomoku15_omok",
        "gomoku15_renju",
        "gomoku15_caro",
        "chess",
        "chess960",
    ] + [f"go{s}_{r}" for s in (9, 13, 19) for r in ("cn", "jp", "kr")]
    write(
        D / "ENGINES138.json",
        dict(
            native_types=["TicTacToe", "Gomoku", "Gomoku15", "Chess", "Go"],
            native_configs=games,
            additional=["gravity_connect4_adapter", "Rapfi_shared_NNUE_freestyle15"],
            external={
                x.name: dict(path=str(x), sha256=sha(x), bytes=x.stat().st_size)
                for x in files
            },
            external_repos={
                "rapfi": subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(ROOT.parent / "rapfi_250615_quartz_bridge_20261125"),
                        "rev-parse",
                        "HEAD",
                    ],
                    text=True,
                ).strip(),
                "connect4": subprocess.check_output(
                    [
                        "git",
                        "-C",
                        str(paths / "pascalpons_connect4"),
                        "rev-parse",
                        "HEAD",
                    ],
                    text=True,
                ).strip(),
            },
            scope="all native game types and server-supported distinct Go/Gomoku15/chess configurations plus Gomoku9; additional local external engines found; no installed Stockfish/KataGo on PATH. No claim other unsearched arbitrary disks. Rapfi bridge freestyle only.",
        ),
    )


def checks():
    ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
    n = 0
    for k in range(1, 5):
        for xs in itertools.product(ints, repeat=k):
            root = (max(-u for l, u in xs), max(-l for l, u in xs))
            for vals in itertools.product(*(range(l, u + 1) for l, u in xs)):
                v = max(-z for z in vals)
                assert root[0] <= v <= root[1]
                for i, (l, u) in enumerate(xs):
                    a = (-u, -l)
                    if a[0] >= max(
                        [-1] + [-l2 for j, (l2, u2) in enumerate(xs) if j != i]
                    ):
                        assert -vals[i] == v
                n += 1
    # unresolved branches are unknown not losses, even after truncated observation
    part = 0
    for k in range(1, 5):
        for xs in itertools.product((-1, 0, 1), repeat=k):
            for mask in range(1 << k):
                bs = [(v, v) if mask >> i & 1 else (-1, 1) for i, v in enumerate(xs)]
                assert (
                    max(-u for l, u in bs)
                    <= max(-v for v in xs)
                    <= max(-l for l, u in bs)
                )
                part += 1
    # exact finite Bayesian decision-value vs entropy; two indistinguishable action choices
    r = random.Random(138)
    voc = 0
    zero = 0
    for _ in range(4000):
        p = [r.randrange(1, 10) for _ in range(4)]
        q = [[r.randrange(-1, 2) for _ in range(3)] for _ in p]
        y = [r.randrange(3) for _ in p]
        v0 = max(sum(p[i] * q[i][a] for i in range(4)) for a in range(3))
        v1 = sum(
            max(sum(p[i] * q[i][a] for i in range(4) if y[i] == b) for a in range(3))
            for b in range(3)
        )
        assert v1 >= v0
        zero += v1 == v0
        voc += 1
    # family balancing: duplicating a rule variant in same family does not create an independent family
    for _ in range(1000):
        v = [F(r.randrange(-8, 9), 8) for _ in range(5)]
        assert sum(v) / 5 == sum([sum([x] * 3) / 3 for x in v]) / 5
    write(
        D / "THEORY138.json",
        dict(
            exact_interval_completions=n,
            partial_branch_cases=part,
            voi_cases=voc,
            zero_voi=zero,
            macro_balance_cases=1000,
            scope="finite exact assertions, not universal performance",
        ),
    )


def prior():
    p = (
        ROOT.parent
        / "quartz_origin137_memory_metacontrol_run_20261203/holdout137.jsonl"
    )
    fixtures = []
    for row in map(json.loads, p.open()):
        for h, rs in [(row["h"], row["first"]), (row["h2"], row["reset"])]:
            if h not in ([39, 23, 27, 47], [21, 4, 1, 16, 22, 19]):
                continue
            fixtures.append(
                dict(
                    h=h,
                    arms={
                        a: dict(
                            nn=z["ec"],
                            best=z["best"],
                            acquisitions=[
                                {
                                    k: q.get(k)
                                    for k in (
                                        "at",
                                        "need",
                                        "headroom",
                                        "root_goal",
                                        "goal",
                                        "path",
                                        "pivot",
                                        "feature137",
                                        "result",
                                        "policy135",
                                        "paid",
                                        "logical",
                                    )
                                }
                                for q in z["meta"]["resident128"]
                                .get("proof133", {})
                                .get("acquisitions", [])
                            ],
                        )
                        for a, (z, c) in rs.items()
                    },
                )
            )
    assert len(fixtures) == 2
    write(
        D / "PRIOR138.json",
        dict(
            source_sha=sha(p),
            fixtures=fixtures,
            finding="T/U rejected direct root-child proof h21..: depth0,pivot false, need1. Conditional root endpoint alone can certify, so the pivot requirement is too strong. Keep both nonpivot and pivot routes in Z; old fixtures not new evidence.",
        ),
    )


if __name__ == "__main__":
    init()
    inventory()
    prior()
    anchors = {
        s: git("rev-parse", s)
        for s in [
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
        ]
    }
    prev = ROOT / "docs/research/quartz_origin137_memory_metacontrol_20261203"
    write(
        D / "DRIFT138.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                x: sha(prev / x)
                for x in (
                    "REPORT137.json",
                    "AUDIT137.json",
                    "NEXT137.md",
                    "MATHHARNESS137.json",
                )
            },
            findings=[
                "Original what/when metacontrol separate from ordinary PUCT and parallelism. Generic proof sidecar does not write empirical N/W or NN values.",
                "Original P1 decision-loss per compute; exact intervals and optimistic score are surrogates, no calibrated posterior. P2 A1 >=30% NN/move remains independent, no heterogeneous aggregate substitute.",
                "P3 GM signatures predictions not tuning targets; FEP distinction of epistemic support vs actual decision gain; memory used only as verified exact information, no biological or IIT identity.",
                "P4 actual evaluator calls (NN only when neural evaluator), visits, legal/transition/proof work and elapsed CPU/wall. Each rule/evaluator cohort separate; macro average across game families, no dominance by Go variants.",
                "Correction: 137 T/U excludes depth0; Z direct witness repaired. Common history key must retain repetition/ko/castling/rule identity; no Gomoku bitmask transplant. Native delegation NOT_RUN.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover prior negative and positive evidence; enumerate engines",
            "Origin137 2,647 receipts; M0300/L10 heterogeneous rare successes, no arena improvement, ordinary memory saved36 NN on24 roots. Inventory ENGINES138 includes all 19 native configs and actual external Rapfi and gravity solver. New main scientific objective generic exact certificate metacontroller; specialized Z repair and M138 direct memory fixture; K138 larger graph/footprint optimization deferred, not pretend.",
        ),
        (
            "R02",
            "Connect primary literature and original architecture",
            "Winands et al. MCTS-Solver https://dke.maastrichtuniversity.nl/m.winands/documents/uctloa.pdf section4.1 exact game theoretical values distinct from simulation values. Lanctot et al. https://scispace.com/papers/monte-carlo-tree-search-with-heuristic-evaluations-using-y58bp85cy3 separate heuristic minimax backups from empirical estimates. Shperberg et al. https://auai.org/uai2017/proceedings/papers/37.pdf BVPI selection overhead amortized, not universal proof. Sezener/Dayan https://arxiv.org/html/2002.04335v2 posterior dynamic value requires assumptions. Kishimoto et al. https://doi.org/10.3233/icg-2012-35302 DAG double counting; use exact path not hash quotient for generic proof. Prior 137 raw fixture analysis PRIOR138.json. No physical thermodynamic identity.",
        ),
        (
            "R03",
            "Define common alternating game and full-history proof identity",
            "Let game state include complete initial setup, rules and legal history; all native adapters must verify current player changes for each traversed move. Terminal payoff in [-1,1] to mover-to-play; unknown interval [-1,1]. State equality for proof is exact move history within a private session with immutable initial state; no TT hash as proof authority, no cross-game memory. Game engines supply legal transitions and terminal outcomes; actual chess/Go semantics are their implementation, not an independent complete rules certification.",
        ),
        (
            "R04",
            "Construct B/S/P/T/R/M and Z mutations",
            "B fixed MCTS baseline, S sparse observed-tree closure at slots, P bounded extra terminal-depth proof on top candidate, T opportunity/cost gate with cheap reply-count and observed bound feature, R=S with resident exact path memory, M=T with same memory. B uses same evaluator, PUCT, cap; immediate root forced check disabled uniformly (baseline not A1). Exact decision only may stop early, otherwise use native best. Q/T candidates not guaranteed to improve empirical strength; rank by actual paired results. Z allows direct root-child need1 certificate potential or pivotal target, repairing observed missing mechanism. M138 disables all subsequent purchases for fixture, exact deletes only.",
        ),
        (
            "R05",
            "Derive interval closure and witness soundness",
            "For alternating zero-sum game, if each child true value v_i in [l_i,u_i], root in [max(-u_i),max(-l_i)]. Unobserved legal children retain [-1,1]; partial legal enumeration must never imply an AND certificate. If lower(a)>=max upper(others), all compatible values choose a optimally; true certified move and payoff independent of evaluator. Induct finite proof depth, no infinite recursion even for cycles. For memory exact path suffix after a known initial state determines exact game state; if path prefix no longer matches actual play, it will never be exactly reused. Reuse does not create empirical visits.",
        ),
        (
            "R06",
            "Derive objective, conditional purchase and macro weighting",
            "Possible witness is not proof probability. Exact Bayesian VOI nonnegative by tower/Jensen; actual finite-policy effects may be signed. T estimates conditional opportunity via optimistic bound and observed branching, not posterior; compare N/S and fixed-buy P. Budget counts state queries, actual apply/legality calls separate, evaluator calls separate. Information gain from known fact is zero; exact cached facts can reduce future compute. Support log-cardinality shrink not posterior entropy. Game-family macro weight 1/|families| times within-family average; variant/evaluator duplicates nested not independent. Gibbs exponential proposal update bounded, not physical free energy. Wolfram verified interval contraction and price inequality.",
        ),
        (
            "R07",
            "Run exact finite validation",
            "THEORY138.json enumerates interval completions, partial branches, exact Bayesian value and macro-duplication identity; not full game proof or observed playing strength.",
        ),
        (
            "R08",
            "Freeze claims, representative domains and external checks",
            "19 native configs and gravity C4, separate real Rapfi NNUE evaluator for freestyle15; Uniform/seeded ShortRollout shared per arm. Exact TTT minimax and C4 external oracle where obtained; other games compare observed certificate and bounded paired continuation/large-budget proxy only. Exclude old fixture from prospective estimates. Actual terminal games only if terminal; bounded nonterminal outcome censored. All arms same evaluator within contrast.",
        ),
        (
            "R09",
            "Translate to native generic search and experimental receipts",
            "Opt-in --hetero138 research runner; use actual MctsEngine and full GameState path, no default server changes except Z and direct memory ablation opt-in mode18. Sidecar scans and probes bounded, exact memo only, include evidence paths for independent replay. External Rapfi bridge strict handshake and WDL/policy validation; C4 adapter independent oracle. Use actual B/S/P/T/R/M at multiple configurations, separate calibration/holdout and game-family evidence.",
        ),
        (
            "R10",
            "Close theoretical scope and bind coding",
            "R1–R10 exact construction and finite evidence. C1–C10 implement/test native generic module, specialized repair, two-own-move memory, exact/external labels, heterogeneous audit/weights/backup. True Bayesian joint posterior, full original A1 P2, capacity stress and permanent K footprint removal remain unresolved.",
        ),
    ]
    for stage, note, body in stages:
        if stage == "R07":
            checks()
        files = [md(stage + ".md", body)]
        if stage == "R01":
            files += [
                D / "ENGINES138.json",
                D / "DRIFT138.json",
                D / "theory138.py",
                D / "checkpoint138.py",
            ]
        if stage == "R02":
            files += [D / "PRIOR138.json"]
        if stage == "R07":
            files += [D / "THEORY138.json"]
        commit(stage, note, files)
