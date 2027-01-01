from checkpoint140 import *
from fractions import Fraction as F
import itertools, random

prev = ROOT / "docs/research/quartz_origin139_priced_learning_20261203"


def checks():
    ints = [(l, u) for l in (-1, 0, 1) for u in (-1, 0, 1) if l <= u]
    n = 0
    soft = 0
    robust = 0
    counter = 0
    for k in range(1, 4):
        for bs in itertools.product(ints, repeat=k):
            p = [F(i + 1, k * (k + 1) // 2) for i in range(k)]
            lb = max(l for l, u in bs)
            b = next(i for i, (l, u) in enumerate(bs) if l == lb)
            witness = next(
                (
                    i
                    for i, (l, u) in enumerate(bs)
                    if l >= max([-1] + [v for j, (a, v) in enumerate(bs) if j != i])
                ),
                None,
            )
            q = p.copy()
            if witness is not None:
                q = [F(int(i == witness)) for i in range(k)]
            else:
                for i, (l, u) in enumerate(bs):
                    if u < lb:
                        q[b] += q[i]
                        q[i] = F(0)
            for v in itertools.product(*(range(l, u + 1) for l, u in bs)):
                delta = sum((y - x) * z for x, y, z in zip(p, q, v))
                assert delta >= 0
                n += 1
                for a in (F(0), F(1, 4), F(1, 2), F(1)):
                    r = [(1 - a) * x + a * y for x, y in zip(p, q)]
                    assert (
                        sum(r) == 1
                        and min(r) >= 0
                        and sum((y - x) * z for x, y, z in zip(p, r, v)) == a * delta
                    )
                    assert sum(abs(y - x) for x, y in zip(p, r)) == a * sum(
                        abs(y - x) for x, y in zip(p, q)
                    )
                    soft += 1
    rng = random.Random(140)
    for _ in range(6000):
        k = 5
        p = [F(x) for x in [rng.randint(1, 8) for _ in range(k)]]
        p = [x / sum(p) for x in p]
        q = [F(x) for x in [rng.randint(1, 8) for _ in range(k)]]
        q = [x / sum(q) for x in q]
        mu = [F(rng.randint(-8, 8), 8) for _ in range(k)]
        err = F(1, 4)
        v = [min(F(1), max(F(-1), m + F(rng.randint(-2, 2), 8))) for m in mu]
        a = sum((y - x) * z for x, y, z in zip(p, q, mu))
        b = sum((y - x) * z for x, y, z in zip(p, q, v))
        tv = sum(abs(y - x) for x, y in zip(p, q)) / 2
        assert b >= a - 2 * err * tv
        robust += 1
        counter += a > 0 and b < 0
    # A finite calibration cell with all successes still permits unseen errors.
    assert F(1, 2) ** 4 > 0
    write(
        D / "THEORY140.json",
        dict(
            exact_teacher_cases=n,
            soft_mixture_cases=soft,
            robust_value_cases=robust,
            positive_estimate_negative_true_counterexamples=counter,
            scope="finite rational verification; conditional robust bound needs actual simultaneous error guarantee; empirical quantile to finite search is not such a guarantee",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS140.json")
    m = w["seq139_proposal"]["masses"]
    w["seq140_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "J": "J",
                "F": "F",
                "E": "F",
                "V": "L",
                "A25": "Distill",
                "A50": "Distill",
                "A100": "Distill",
                "W0": "Distill",
                "W50": "Distill",
                "G": "Distill",
                "C": "Distill",
                "Selected": "Distill",
                "Z": "Z",
                "K": "K",
                "R": "R",
            }.items()
        },
        events=[],
        credited={},
        scope="typed paired search cost and learning effect; legacy masses preserved; no posterior probabilities",
    )
    write(D / "MATHHARNESS140.json", w)
    e = read(prev / "ENGINES139.json")
    assert len(e["lanes"]) == 23
    for k, z in e["external"].items():
        assert sha(z["path"]) == z["sha256"], k
    write(D / "ENGINES140.json", e)
    anchors = {
        s: git("rev-parse", s)
        for s in (
            "15f3a198:docs/CONTROLLER_NOTES.md",
            "15f3a198:docs/QUARTZ_THEORY.md",
            "3bcaa435:docs/legacy/mcts_study/thermodynamic-mcts-research-proposal_1.md",
            "7241ad0c:docs/THESIS.md",
        )
    }
    write(
        D / "DRIFT140.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT139.json",
                    "NEXT139.md",
                    "AUDIT139.json",
                    "MATHHARNESS139.json",
                )
            },
            findings=[
                "P1 decision-loss reduction per compute, P2 original A1 NN>=30% reduction + noninferiority remain separate, P3 GM signature predicted not trained, P4 charge wall/CPU including child.",
                "139 J/M .7813 macro yet J/B raw CPU >1; hard corrected teacher only 22 policy changes in735, 18 identical lanes, changed-model arena7W13L. Keep exact theorem but modify magnitude, sampling and approximate information source.",
                "Separate exact facts from approximate Q. No fake N/W. Preserve six-game-family macro and all23 configurations; actual external references and real NN models. Native subagent unavailable, serial/parallel lane fallback.",
                "Scope E is conservative terminal-hint preflight candidate, not fully event-driven frontier; new V runtime stop based on finite-reference empirical risk, not calibrated Bayesian minimax posterior. G140 notification and footprint remain open.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Fix science scope from Origin139 and original thesis",
            "L140 soft exact correction, certificate-enriched weighting with matched weighted baseline, proof-free Gibbs teacher and conservative empirical gap gate. V140 actual native stopping at 12/32 based on measured calibration prefixes, same evaluator and max64, finite B128 proxy. E140 terminal-hint preflight avoids observed scan when no hints or retained facts; not parity-required with F because budget use changes. All23 lanes, external assets locked. No default promotion.",
        ),
        (
            "R02",
            "Bind original sources and applicable derivations",
            "Grill et al. https://proceedings.mlr.press/v119/grill20a.html Eq7 reverse KL regularized policy optimization; forward KL Gibbs contrast in Eq8 discussion. Our teacher tilt uses forward KL and empirical Q, no claim same as PUCT or their guarantee. Hay et al. https://proceedings.mlr.press/r10/hay12a.html Bayesian selection not cumulative regret. Callaway et al. https://proceedings.mlr.press/r16/callaway18a.html BMPS combines myopic/perfect information features, motivates calibration and overhead. Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html dynamic computation values. FEP inspiration separates instrumental from epistemic gain; no literal neural equivalence.",
        ),
        (
            "R03",
            "Define finite teacher, reference, risk and cost",
            "v true game value, p empirical B visits; q exact corrected J bounds. Soft mixture q_a. Approximate estimated values mu from actual root Q, support p>0. For Gibbs g_beta proportional p exp(beta*mu), empirical score not posterior. Calibration epsilon quantile of max |mu64-mu128| on shared visited arms, finite reference only, C gate if estimated gain exceeds epsilon L1. V compares actual prefix choice with B128 and B64, p_chosen=chosen visits/total, no fake visits. Cap64, B128 quality proxy, exact labels separate.",
        ),
        (
            "R04",
            "Construct competing mutations",
            "A25/A50/A100 blend both policy and exact value; W0/W50 same per-example weight 1+3*changed, equal steps and same states (weighted sampling objective, not extra observations); G Gibbs beta=.5 on p support, C same only if positive conservative proxy gain; all keep value B unless exact mix. B plain. Calibration selects per lane if both seeds reduce proxy loss by >=1%, else B. V threshold among .35,.5,.65,.8 with early slot12 or32, min4 stopped calibration states, no excess B128 disagreement vs B64 and lower measured calls. E skip F scan if no reachable terminal hint depth3 and empty memory; correctness preserved (only removes search), not equivalent certificates or costs.",
        ),
        (
            "R05",
            "Derive pointwise soft and error-sensitive objective",
            "q_a=(1-a)p+a q; for any compatible v, v·(q_a-p)=a v·(q-p)>=0. L1 change and logit CE gradient scale linearly. KL(p||q_a)<=-log(1-a), a<1, because q_a>= (1-a)p. For any |v_i-mu_i|<=eps on support, v·(g-p)>=mu·(g-p)-eps||g-p||_1. Gibbs maximizes mu·g-beta^-1 KL(g||p), so estimated gain>= beta^-1 KL(g||p)>=0. Positive estimated gain need not be true (finite counterexample). C threshold uses observed calibration errors not certified bound, so conditional theorem not guarantee. Weighted CE estimates tilted state distribution; must use same weights in W0 and W50 to isolate target.",
        ),
        (
            "R06",
            "Check limiting cases and cost semantics",
            "a=0 identity, a=1 hard; support zeros no invented visits; Gibbs beta=0 identity; mu constant identity. Finite reference disagreement is 0/1 decision proxy not exact regret; V gate can miss unseen better arms, hence no certified halt and log approximate stop. Replayed same seed prefix ensures controlled empirical intervention, actual V run required. E skipped scans never create facts, subsequent facts checked via old verifier; TT hint absence not rule truth. FEP and IIT-inspired overlap kept as diagnostics not biological identity. Wolfram exact soft/robust algebra checked.",
        ),
        (
            "R07",
            "Execute exact finite rational checks",
            "THEORY140.json enumerates compatible value vectors and mixtures; random rational robust error bound checks with explicit counterexamples to estimated improvement. No student generalization theorem.",
        ),
        (
            "R08",
            "Freeze scientific design and validation splits",
            "Natural new train64, calibration24, test24 per lane; 2 optimizer seeds and 32 full-batch steps. Independent seed families, feature duplicates excluded from cal/test. B/J/B128 actual teachers for cal/test; train B/J actual; G/C from actual B root Q. Freeze epsilon, alpha/teacher choice and V thresholds before test. Six family balancing. Native B/Q selected plus fixed hard diagnostic inference; actual color swaps, capped nonterminal censored. External reference on matching subsets and X1 fixture replay only.",
        ),
        (
            "R09",
            "Bind implementation and receipt contract",
            "New opt-in hetero140 CLI derived from 139, same native GameState, Rapfi child clock, no production changes. Receipt includes actual root Q aligned with counts and checkpoint best share/time. V policy read from frozen per-lane env, actual early halt separate from certificate. E terminal hint recursion capped depth3, report checks/skip. Train Python models compatible with QZ139MLP Rust evaluator and compare predictions. Use actual costs, exact oracles, independent serialized fact memory, no alias/censor recredit.",
        ),
        (
            "R10",
            "Close bounded theory and coding handoff",
            "R1-R10 actual construction and verification. C1-C10 implement and run all23 lane panels and small training, actual engine references, publication and restore. Deferred full event notification, permanent Entry footprint, lifetime price and genuine Bayesian posterior; do not call these done. Prior exact fixture and historical evidence remain.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        files = [md(st + ".md", body)]
        if st == "R01":
            files += [
                D / "checkpoint140.py",
                D / "theory140.py",
                D / "ENGINES140.json",
                D / "DRIFT140.json",
            ]
        if st == "R07":
            files += [D / "THEORY140.json"]
        commit(st, title, files)
