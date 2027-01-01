from checkpoint143 import *
from fractions import Fraction as F
import itertools, random

prev = ROOT / "docs/research/quartz_origin142_budgeted_metacontrol_20261203"


def checks():
    ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
    n = soft = ties = 0
    for k in range(1, 5):
        for bs in itertools.product(ints, repeat=k):
            p = [F(i + 1, k * (k + 1) // 2) for i in range(k)]
            ell = max(l for l, u in bs)
            T = [i for i, (l, u) in enumerate(bs) if l == ell]
            D0 = [i for i, (l, u) in enumerate(bs) if u < ell]
            mass = sum(p[i] for i in D0)
            q = p.copy()
            for i in D0:
                q[i] = F(0)
            for i in T:
                q[i] += mass * p[i] / sum(p[j] for j in T)
            assert sum(q) == 1 and min(q) >= 0
            g = sum(p[i] * (ell - bs[i][1]) for i in D0)
            assert g >= 0
            if len(T) > 1 and mass:
                ties += 1
            for v in itertools.product(*(range(l, u + 1) for l, u in bs)):
                delta = sum((y - x) * z for x, y, z in zip(p, q, v))
                assert delta >= g
                n += 1
                for a in (F(0), F(1, 4), F(1, 2), F(1)):
                    z = [x + a * (y - x) for x, y in zip(p, q)]
                    assert (
                        sum(z) == 1
                        and sum(abs(y - x) for x, y in zip(p, z)) / 2 == a * mass
                    )
                    assert sum((y - x) * v0 for x, y, v0 in zip(p, z, v)) >= a * g
                    soft += 1
    # Clopper-Pearson zero event upper bound and monotonicity.
    assert F(85, 100) ** 24 < F(5, 100) and F(9, 10) ** 24 > F(5, 100)
    # Incremental path evidence closure: for finite trees, any subset of genuine
    # terminal facts closed upwards by exact negamax cannot contradict full truth.
    r = random.Random(143)
    trees = events = derived = 0
    for _ in range(1500):
        kids = {}
        truth = {}

        def build(p, depth):
            if depth == 0 or (p and r.randrange(4) == 0):
                truth[p] = r.randrange(-1, 2)
                return
            kids[p] = [p + (i,) for i in range(r.randrange(1, 5))]
            for q in kids[p]:
                build(q, depth - 1)
            truth[p] = max(-truth[q] for q in kids[p])

        build((), 4)
        term = [p for p in truth if p not in kids]
        r.shuffle(term)
        facts = {}
        for t in term[: r.randrange(len(term) + 1)]:
            facts[t] = truth[t]
            events += 1
            for d in range(len(t) - 1, 0, -1):
                p = t[:d]
                if p in facts:
                    continue
                vs = [-facts[q] if q in facts else None for q in kids[p]]
                if 1 in vs:
                    facts[p] = 1
                    derived += 1
                elif None not in vs:
                    facts[p] = max(vs)
                    derived += 1
                if p in facts:
                    assert facts[p] == truth[p]
                else:
                    break
            assert all(truth[p] == v for p, v in facts.items())
        trees += 1
    # Robust projection improves error against every compatible exact value.
    proj = 0
    for l, u in ints:
        for x in (F(i, 8) for i in range(-8, 9)):
            z = min(F(u), max(F(l), x))
            for v in range(l, u + 1):
                assert (z - v) ** 2 <= (x - v) ** 2
                proj += 1
    write(
        D / "THEORY143.json",
        dict(
            strict_transfer_cases=n,
            soft_transfer_cases=soft,
            tied_recipient_cases=ties,
            tree_cases=trees,
            terminal_events=events,
            derived_facts=derived,
            projection_cases=proj,
            cp_zero24_upper=1 - 0.05 ** (1 / 24),
            scope="exact finite assertions; no statistical guarantee for correlated MCTS or distribution shift",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS143.json")
    m = w["seq142_proposal"]["masses"]
    w["seq143_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "T": "K",
                "S25": "A25",
                "O25": "A25",
                "OC": "A25",
                "OV": "DV",
                "O100": "A25",
                "A": "A4",
                "V": "V",
                "O": "N",
                "S": "N",
                "C3LI": "C3LI",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="typed single-trace teacher, matched call allocation, split risk and overhead; historical bank preserved",
    )
    write(D / "MATHHARNESS143.json", w)
    e = read(prev / "ENGINES142.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES143.json", e)
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
            "af2f4c19:docs/research/quartz_p2_native_20261201/evidence/heldout/VERDICT.json",
        )
    }
    write(
        D / "DRIFT143.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT142.json",
                    "NEXT142.md",
                    "AUDIT142.json",
                    "MATHHARNESS142.json",
                    "HISTORICAL_P2_142.json",
                )
            },
            historical_p2=read(prev / "HISTORICAL_P2_142.json")["verdict"],
            findings=[
                "Historical C3LI P2 achieved X1; Origin142 gate rejected, A4 changes 413/552 decisions but proxy gain tiny, H half payload slower, K selected all23 at equal B+J calls. Preserve original P1 posterior regret per actual cost, P3 signatures emergent, P4 real clocks.",
                "S143 final observation and O143 actual expansion/terminal path events without extra NN or changed empirical backup. Strict dominance transfer preserves ties, no arbitrary collapse. T wall-budget ordinary teacher separately measured, not exact CPU match. A adaptive m=1/2/4/8 actual forced iteration, exact call matched C. V prices residual pseudo-interval risk, unseen arms upper1; freeze calibration before acceptance and acceptance before test, no population safety claim.",
                "O path-local memory avoids frontier index, may lose TT alias coverage; exact proof identity typed history, do not claim E/N/H parity or allocator measurements. Separate all23 native configs, actual Rapfi, external solvers and X1 fixtures. No native delegation. Original A1 runtime not changed nor new P2 trial in this bounded round.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Lock current question and historical objective",
            "Origin142 K won all23 equal-call learner selection. Test whether the extra evaluator work can be eliminated via same-trace exact teacher without altering MCTS. S final scan, O actual path-local expansion/terminal observation; B same trace, T ordinary time-budget comparator; A adaptive block and C exact call match, V residual risk price. Preserve historical C3LI P2 and four NN7 hash identities.",
        ),
        (
            "R02",
            "Bind solver, expert iteration and decision risk literature",
            "Winands et al https://dke.maastrichtuniversity.nl/m.winands/documents/TCIAIG_mctsloa.pdf sec IV.A proven negamax backup, unlike their infinity-in-selection we keep facts outside N/W; Anthony et al https://arxiv.org/abs/1705.08439 expert iteration separates search/planning and learning; Angelopoulos et al https://arxiv.org/abs/2208.02814 conformal risk control requires exchangeable monotone bounded losses; our signed decision risk not monotone, use split zero-event bound only on frozen policy. Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html conditional expected regret drop. Cognitive separation of decision relevant info from exploration, no literal FEP/IIT identity.",
        ),
        (
            "R03",
            "Define exact facts and data cost",
            "MCTS ordinary counts N and return sums W; typed absolute history proof map. Sound terminal values from rules, derived parent win if child loss, else only if every legal child exact. Unobserved unknown [-1,1]. O bounded depth3, cap192, only actual expansion/terminal events on path; safe incomplete, no alias authority. S posttrace depth3 scan on same engine. Compare actual evaluator calls, empirical counts/Q and decision; observer does not choose actions. T wall target O measured, bounded iterations; overshoot and actual CPU/wall measured, no false equal cost.",
        ),
        (
            "R04",
            "Construct mutations",
            "S25/O25 strict transfer alpha .25; O100 full strict; OC inclusive tied uncertain only if certified best; OV interval projection value only; B cheap empirical; T actual wall-target B. Preserve all tied certified recipients, redistribute proportionally to baseline mass or uniform if none. A choose block m in 1,2,4,8 maximizing conditional Beta value/m, execute actual same branch for m iterations, C ordinary exact call budget comparator. V compute residual visited pseudo intervals and worst unseen upper1, rate risk/estimated remaining calls at12/32, threshold calibrated. Independent acceptance then new test. No default.",
        ),
        (
            "R05",
            "Derive strict transfer and projection",
            "Let ell=max L, D={i:U_i<ell}, T={i:L_i=ell}, disjoint; shift p(D) to T with q_T proportional p_T or uniform if zero. For v in box, (q-p)·v >=sum_D p_i(ell-U_i)>=0. TV(p,q)=p(D). Soft alpha scales both. Conditional on unchanged outside D∪T and p_T>0, KL(q||p) minimized by proportional q_T via chain rule; not arbitrary witness collapse. Inclusive shift from unknown non-T U<=ell only when ell>=all U, zero gain permitted, keep exact ties. Root V lies [max L,max U]; clamp empirical value to interval cannot increase squared error to any compatible v. These are teacher pointwise facts, not student generalization.",
        ),
        (
            "R06",
            "Induction and risk bounds",
            "Path-local terminal evidence replay is sound, derive only ancestors when new facts added; never trust TT hint, stop cap leaves unknown, no writes into engine empirical state. Each observed non-root path fact is exact by induction; closure incomplete due to alias paths and finite cap. O and B same actual search prefix, measure parity. Conditional Beta block value from 142, cost m logical, actual calls charged. V uses pseudo interval radius sqrt((1-mu²)/(n+3)); unseen arm [-1,1], exact terminal intervals. Not a confidence interval. For frozen policy with iid representative roots and zero risk violations among n, 1-.05^(1/n) upper bound on unconditional event risk; for n=24 .1173, not conditional among stops. No independence established; use descriptive separate acceptance and 0.15 design bound. No conformal monotonicity claim.",
        ),
        (
            "R07",
            "Run exact finite assertions",
            "THEORY143.json: exact rational transfer and projection, finite path closure on randomized trees, zero event risk arithmetic. Wolfram affine and elementary bound checks. No implication of true MCTS posterior.",
        ),
        (
            "R08",
            "Lock panel and decisions",
            "23 lanes, 64 train/24 fit/24 acceptance/24 test, half train actual two-step on-policy prefix; two matched initializations, 32 Adam updates. B/S/O traces at64, T wall-target O capped512; compare models to B, T, same states. V thresholds chosen fit only, independent acceptance with >=4 actual intended halts and zero >.1 paired degradation plus mean<=.02, then sealed. Test full 23, actual native games and learned models, exact oracles and external refs. A/C exact-call match conditional, unmatched recorded. O path collector instead of dense index; full A1 replay fixture only.",
        ),
        (
            "R09",
            "Executable maps and validation",
            "Opt-in hetero143 native copy, actual synchronous select/expand/backprop observer on selected path, cap192, no new node fields, exact facts checked. B, S, O empirical parity assert on all roots; T actual time debit; N/W never synthesized. Training target, independent NumPy model reader, exact oracle and X1 fixture; compare B/V timing pairs reversed if feasible. A allocation logs actual iterations and paid calls. Keep source hash and immutable stage receipts.",
        ),
        (
            "R10",
            "Close bounded theory",
            "All ten R stages constructed and checked; C executes actual new data and training. Deferred dense arena-index allocator and parallel A1 risk integration, genuine posterior and research-grade P2 generality remain unresolved. No default promotion.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint143.py",
                D / "theory143.py",
                D / "ENGINES143.json",
                D / "DRIFT143.json",
            ]
        if st == "R07":
            fs += [D / "THEORY143.json"]
        commit(st, title, fs)
