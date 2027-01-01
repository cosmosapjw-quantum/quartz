from checkpoint142 import *
from fractions import Fraction as F
from math import comb
import random, gzip, collections, itertools

prev = ROOT / "docs/research/quartz_origin141_evaluator_metacontrol_20261203"
hist = "af2f4c19861204895a13e9cd4c64b6d9d88f9a46"
prefix = "docs/research/quartz_p2_native_20261201/"


def historical():
    paths = [
        prefix + "evidence/heldout/VERDICT.json",
        prefix + "evidence/heldout/C3LI_64__vs__A1_64.jsonl.gz",
        prefix + "heldout_openings.json",
    ]
    raw = [
        subprocess.check_output(["git", "show", hist + ":" + p], cwd=ROOT)
        for p in paths
    ]
    v = json.loads(raw[0])
    rows = [json.loads(s) for s in gzip.decompress(raw[1]).splitlines()]
    assert len(rows) == 600
    c = collections.Counter()
    m = collections.Counter()
    for r in rows:
        assert r["x"] == "C3LI@64" and r["y"] == "A1@64" and r["model"] == "X1"
        c["score"] += r["x_score"]
        for a in ("X", "Y"):
            z = r["agg"][a]
            c[a + "rows"] += z["rows"]
            c[a + "moves"] += z["moves"]
            assert all(
                x["rows"] == x["ec"]
                and not x.get("illegal")
                and not x.get("server_restart")
                for x in r["moves"]
            )
        m[r["opening_id"]] += 1
    assert len(m) == 300 and set(m.values()) == {2}
    ratio = c["Xrows"] / c["Xmoves"] / (c["Yrows"] / c["Ymoves"])
    assert abs(ratio - v["primary"]["ratio_ec"]) < 1e-12
    assert abs(c["score"] / 600 - v["primary"]["score_x"]) < 1e-12
    write(
        D / "HISTORICAL_P2_142.json",
        dict(
            commit=hist,
            prereg="9a97b1f9",
            verdict=v["primary"],
            computed=dict(c),
            ratio=ratio,
            source_sha={p: hashlib.sha256(b).hexdigest() for p, b in zip(paths, raw)},
            scope="historical byte replay of committed 600 games, reported historical bootstrap bounds not recomputed here; current runtime new experiment separate",
        ),
    )


def beta_prob(a, b, k, m):
    def rising(x, n):
        r = F(1)
        for j in range(n):
            r *= x + j
        return r

    return F(comb(m, k)) * rising(a, k) * rising(b, m - k) / rising(a + b, m)


def checks():
    n = pos = nonmyopic = 0
    for a in range(1, 10):
        for b in range(1, 10):
            mu = F(a - b, a + b)
            for o in [F(i, 16) for i in range(-16, 17)]:
                gs = []
                for m in (1, 2, 4):
                    pp = [beta_prob(a, b, k, m) for k in range(m + 1)]
                    ms = [F(a - b + 2 * k - m, a + b + m) for k in range(m + 1)]
                    assert sum(pp) == 1 and sum(x * y for x, y in zip(pp, ms)) == mu
                    g = sum(p * max(t, o) for p, t in zip(pp, ms)) - max(mu, o)
                    assert g >= 0
                    gs.append(g)
                    n += 1
                    pos += g > 0
                assert gs[0] <= gs[1] <= gs[2]
                nonmyopic += gs[0] == 0 and gs[2] > 0
    r = random.Random(142)
    costcases = 0
    matched = 0
    for _ in range(10000):
        b = r.randrange(1, 66)
        j = r.randrange(0, 66)
        target = b + j
        # costs count actual calls; zero-call iterations are permitted.
        calls = 1
        for _ in range(512):
            if calls == target:
                break
            calls += r.randrange(2)
        assert calls <= target
        matched += calls == target
        costcases += 1
    # pack pointer alignment and min depth invariant in a bounded synthetic map.
    packed = 0
    for _ in range(1000):
        d = {}
        s = set()
        for _ in range(100):
            k = r.randrange(40) * 16
            a = r.randrange(3)
            d[k] = min(d.get(k, 3), a)
            old = [i for i in range(3) if (k | i) in s]
            if not old or a < old[0]:
                for z in old:
                    s.remove(k | z)
                s.add(k | a)
            assert len(s) == len(d) and all((k | i) in s for k, i in d.items())
            packed += 1
    write(
        D / "THEORY142.json",
        dict(
            beta_block_cases=n,
            positive=pos,
            one_step_zero_four_step_positive=nonmyopic,
            call_budget_cases=costcases,
            matched=matched,
            packed_depth_cases=packed,
            scope="exact finite stationary binary model; block value not true MCTS posterior; debit matching finite simulated 0/1 increments, native execution separately",
        ),
    )


if __name__ == "__main__":
    w = read(D / "MATHHARNESS142.json")
    m = w["seq141_proposal"]["masses"]
    w["seq142_proposal"] = dict(
        masses={
            k: m[v]
            for k, v in {
                "B": "B",
                "V": "V",
                "VC": "V",
                "C3LI": "Z",
                "K": "B",
                "H": "N",
                "N": "N",
                "A4": "A",
                "A25": "A25",
                "D": "D",
                "DP": "DP",
                "DV": "DV",
                "W0": "W0",
                "Selected": "Selected",
            }.items()
        },
        events=[],
        credited={},
        scope="signed typed current matched evidence only; past P2 separate",
    )
    write(D / "MATHHARNESS142.json", w)
    e = read(prev / "ENGINES141.json")
    assert len(e["lanes"]) == 23
    paths = {
        "41": (
            "~/Dropbox/personal_projects/quartz_kinetic46_confirm_backups/models/seed_41_gen2.pt",
            "d058771b43e948a9dec121be72bc0aa4228b2bdd9d1b52e55ccdc36626ca471b",
        ),
        "101": (
            "~/Dropbox/personal_projects/quartz/results/phase15_stage7/gomoku7/training/seed_101/best.pt",
            "887b8b9d1861857824e1aec6ca46eb8c89551c7ea3af2774becdd905d661d211",
        ),
        "211": (
            "~/Dropbox/personal_projects/quartz/results/phase8c_v4_kl_lucb_stop/gomoku7/models/T1_noS_noVL/seed_11/latest.pt",
            "6363a1205555df223970771e63fd87846b41172e8403e1a38e3983a989839dbb",
        ),
        "X1": (e["external"]["x1_model"]["path"], e["external"]["x1_model"]["sha256"]),
    }
    for k, (p, h) in paths.items():
        p = Path(p).expanduser()
        assert sha(p) == h
        e["external"]["NN7_" + k] = dict(path=str(p), sha256=h, bytes=p.stat().st_size)
    for k, v in e["external"].items():
        assert sha(v["path"]) == v["sha256"], k
    write(D / "ENGINES142.json", e)
    historical()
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
        D / "DRIFT142.json",
        dict(
            base=BASE,
            anchors=anchors,
            prior={
                k: sha(prev / k)
                for k in (
                    "REPORT141.json",
                    "NEXT141.md",
                    "AUDIT141.json",
                    "MATHHARNESS141.json",
                )
            },
            historical_P2="af2f4c19 raw historical 600 games replay, C3LI 0.48428 cost ratio and .55333 score, historical CI criteria passed for X1; earlier reports saying untested refer only to new variants, historical P2 explicitly established in scope. C3LI is not generic V.",
            findings=[
                "P1 expected decision-loss reduction per cost, P2 historical same-evaluator A1 contrast 0.05 margin, P3 signatures emergent, P4 actual costs. 141 V on Rapfi 37.49% lower NN/move but 11W13L, no noninferiority. A one-step zero decision improvement; N parity but aggregate CPU increase. D near neutral; B+J generation debit previously unmatched.",
                "142 V actual search_nn request-scoped stop on A1 or C3LI, same cfg otherwise; parallel in-flight work charged, no exact certificate from share. Calibrate four gates on new root probes and finite reference; independent small paired arena, historical 300-pair P2 not superseded. All four verified NN7 checkpoints.",
                "H packed depth map; A4 block pseudo KG; L actual call-budget matched K vs B+J D/soft and policy/value separation, on-policy shared trajectory. All23 and actual external refs. Native subagent not exposed.",
            ],
        ),
    )
    stages = [
        (
            "R01",
            "Recover historical P2 and lock new bounded scope",
            "Historical P2 was achieved in documented EXIT1 stratum; this run tests incremental approximate halt plus existing exact mechanisms, not first P2. Four locked models, all23 native lanes and prior source. Same A1 cfg, actual physical NN rows and parallel drain. No default promotion.",
        ),
        (
            "R02",
            "Bind primary literature and prior evidence",
            "Hay et al https://arxiv.org/html/1207.5879v1 Def13-14 independent-action blinkered computation, myopic premature stopping; Sezener https://arxiv.org/html/1811.03035 notes stateful root arms nonstationary; Sezener/Dayan https://proceedings.mlr.press/v124/sezener20a.html Def4/Prop2 expected regret reduction conditional belief model; Tolpin/Shimony https://ojs.aaai.org/index.php/AAAI/article/view/8126 simple regret. Use Beta block proxy only under binary stationary conditional model, not genuine MCTS posterior. Historic prereg and raw 600-game audit.",
        ),
        (
            "R03",
            "Define costs, risk and evaluation",
            "A1@64 actual search_nn and same C3LI@64 exact control. Requests optional gate slot/share only, snapshot actual n and committed visits, may drain in-flight up to workers, charge every physical NN row. Shadow reference A1@128 finite search policy mass, not true regret. Calibration candidate selection by actual NN reduction and reference-set disagreement; exact terminal safety comparison independent. Separate calibration roots/arena opening families, historical 0.05 margin and .70 ratio. Bootstrap pairs and explicit small-sample limitation.",
        ),
        (
            "R04",
            "Construct mutations",
            "V142 A1 plus threshold gate; VC142 C3LI plus same gate, retain exact certificates and decided-leaf logic; C3LI historical positive control. A4 block KG over four actual forced iterations, ordinary PUCT fallback, compare with B. H packed aligned node address/depth set vs N map (no permanent Entry expansion). K baseline buys exact B+J evaluator debit up to bounded visit cap, C3LI certificate aliases no redundant B+J when B already certified. D/DP/DV/A25 vs K and cheap B, W0 sampling effect. Shared on-policy prefix generation costs.",
        ),
        (
            "R05",
            "Derive nonmyopic block value",
            "Beta(a,b) latent Bernoulli, m samples, k positives beta-binomial P(k)=choose(m,k)(a)_k(b)_(m-k)/(a+b)_m; mu_k=(a-b+2k-m)/(a+b+m). V_m=E max(mu_k,o)-max(mu,o)>=0 by posterior martingale/Jensen, V_m nondecreasing via conditional Jensen. Example a=b=1,o=.4: one sample max mu'=1/3<.4 ->0; four successes mu'=2/3>.4 -> positive. Price V_m/m, finite assumption not MCTS. Exact call budget B+J match K if increment in {0,1} and budget reached; no extra dummy calls, unmatched excluded from matched learning. Teacher correction retains prior robust value TV theorem; stronger equal-debit K is a distinct teacher, no dominance theorem versus K.",
        ),
        (
            "R06",
            "Validate assumptions and failure modes",
            "Pointer packing if arena node alignment>=4; (addr|depth) injective for depths0,1,2; replace deeper key on shorter alias, no dereference. Full materialization no PW monotonic events, same as N, cost space payload not allocator bytes. Parallel snapshot non-atomic edge counts, observed gate check exactly once; actual returned move may differ due drain, do not claim prefix parity or certified stop. Hoeffding or bootstrap on paired clusters, dependence across models/positions explicit. FEP instrumental vs epistemic, no literal IIT or thermodynamics.",
        ),
        (
            "R07",
            "Execute rational and finite checks",
            "THEORY142 exact Beta-binomial probabilities, martingale/monotonicity and counterexamples to myopic, finite call-debit and packed-map checks. Wolfram verified affine gain and convexity relation. Historical raw count replay.",
        ),
        (
            "R08",
            "Freeze panels and admission",
            "Four NN7 identities, fresh D4 4-ply root probes separate cal/arena, 8 paired openings per model for each contrast, compare C3LI and V/VC when selected. Historical thresholds .70 and .45; pilot not research-grade. All23 native: 64 train,24 cal/test per lane, mixed shared random/on-policy legal history, actual K debit, same 2 seeds/32 Adam. Native Rapfi earlier/mid/late paired games. E/N/H128 reversed order, A4 native actual. External refs and X1 fixture replay where feasible.",
        ),
        (
            "R09",
            "Executable contracts",
            "Opt-in request guard and parallel latch in search_nn, report actual root gate snapshot, no environment mutation, existing A1 unchanged. New hetero142 module reuses native adapters, packed registry, block root iteration, K exact call cap. Actual teacher and model bytes, same Rust evaluator. Independent replay and external rule checks, historical failures separate.",
        ),
        (
            "R10",
            "Close theory and coding handoff",
            "Derivations and finite checks complete for bounded research unit, real C experiments next. No global posterior, P2 transfer/general strength, lifetime memory pricing or full allocator instrumentation claimed.",
        ),
    ]
    for st, title, body in stages:
        if st == "R07":
            checks()
        fs = [md(st + ".md", body)]
        if st == "R01":
            fs += [
                D / "checkpoint142.py",
                D / "theory142.py",
                D / "ENGINES142.json",
                D / "DRIFT142.json",
                D / "HISTORICAL_P2_142.json",
            ]
        if st == "R07":
            fs += [D / "THEORY142.json"]
        commit(st, title, fs)
