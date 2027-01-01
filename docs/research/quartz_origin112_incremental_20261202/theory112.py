from checkpoint112 import *
import random, collections as C, gzip
from delta112 import *


def main():
    assert (
        git("rev-parse", "HEAD") == BASE
        and git(
            "ls-remote", "origin", "refs/heads/research/quartz-origin111-proof-20261202"
        ).split()[0]
        == BASE
    )
    s = read(P111 / "SOURCE111.json")
    src = dict(
        base=BASE,
        tree=git("rev-parse", "HEAD^{tree}"),
        p2=git("rev-parse", "research/quartz-p2-native-20261201"),
        origin110=git("rev-parse", "research/quartz-origin110-sequential-20261201"),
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
        P111 / "REPORT111.json",
        P111 / "MATHHARNESS111.json",
        P111 / "PLAN111.json",
        P111 / "THEORY_CHECK111.json",
        P111 / "COGNITIVE111.json",
        P2D / "MATHHARNESS_P2.json",
        P2D / "PREREG_HELDOUT.json",
        P2D / "evidence/heldout/VERDICT.json",
        P2 / "results_p2/exit/exit1.pt",
        RUN111 / "mcts_demo111",
    ]:
        src["inputs"][str(f)] = sha(f)
    assert (
        src["inputs"][str(P2 / "results_p2/exit/exit1.pt")]
        == read(P2D / "PREREG_HELDOUT.json")["evaluator"]["sha256"]
    )
    write(D / "SOURCE112.json", src)
    w = read(P111 / "MATHHARNESS111.json")
    p = w["seq111_proposal"]["masses"]
    b = w["bank"]
    w["seq112_proposal"] = dict(
        masses={
            "D5": p["F5"],
            "E5": (p["F5"] + p["M5"]) / 2,
            "R5": b["GUARD_REUSE"] / 1024 * p["F5"],
            "F3": p["F3"],
            "F5": p["F5"],
            "M5": p["M5"],
        },
        evidence_ids=[],
        scope="conditional proposal scores, not probabilities; exact-kernel, horizon and reuse distinct",
        p2_ledger_sha=sha(P2D / "MATHHARNESS_P2.json"),
    )
    write(D / "MATHHARNESS112.json", w)
    f = md(
        "R01_CONTRACT.md",
        """Origin111 native base; P2 prior achieved only EXIT1 scope, unchanged. Question: can an exact delta computation replace repeated shallow proof profiles, and can deterministic cached proof results be safely reused? D5 exact F5 cap4 equivalent, E5 all eligible forcing pairs, R5 E5+bounded per-search exact-key cache. Fixed M5/F5/F3 strong comparators. CPU same EXIT1, fresh paired pilot and actual native same-root tests. N1 independent learning remains open; attempt a bounded A1-target new model only if separate resources permit, do not promote. Native agents NOT_RUN, serial fallback.""",
    )
    commit(
        "R01",
        "Lock Origin111, P2 lineage and exact incremental/reuse research question",
        [f, D / "SOURCE112.json", D / "checkpoint112.py", D / "theory112.py"],
    )
    f = md(
        "R02_LITERATURE.md",
        """Allis et al. Go-Moku solved by new search techniques (1993), section 4, https://cdn.aaai.org/Symposia/Fall/1993/FS-93-02/FS93-02-001.pdf: gain/cost/rest squares, threat dependency and conflict; our monotone singleton reply case avoids all-defenses approximation. Muller Proof-Set Search (2002), SciSpace https://scispace.com/papers/proof-set-search-37pmgrcum0 : transpositions cause dependent proof effort, cannot sum independent proof numbers. Yoshizoe et al. LDFPN (IJCAI 2007), https://www.ijcai.org/Proceedings/07/Papers/387.pdf: hybrid threat depth and proof/disproof order. Randall et al. Expected Work Search (IJCAI 2024), https://ijcai.org/proceedings/2024/0774.pdf: combine win and proof size estimates to minimize work; our delta reduces work deterministically, no theorem transfer. Sezener/Dayan dynamic VOC and P2 exact leaf context retained. Primary excerpts from Exa, Parallel, SciSpace; no novelty or full-text theorem reliance. Origin111 M5/F5 actual 32 games score .5, NN ratio .989, CPU .983 despite 52.65% fewer continuation probes; target profile work and reuse rather than more threshold variants.""",
    )
    commit(
        "R02",
        "Connect threat dependence, transpositions and expected proof work to actual failures",
        [f],
    )
    f = md(
        "R03_DOMAIN.md",
        """Unrestricted placement k4 7x7; current mover A, opponent B, no capture/forbidden rules. Nonterminal, no immediate mover win, opponent winning set size<=1, legal m must remove W_B, N_A(m)={r}. All other replies concede immediate win. Exact bit masks disjoint. UNKNOWN is deterministic result of a bounded proof procedure, not minimax draw. Cache key ordered (A,B,mode) and scope fixed game/rules, cap and algorithm; no Zobrist-only equality, no sharing evaluator-dependent values. Only R5 caches E5 per search; no cross-search state or changed policy. TT cache hit accounting separate from NN cache.""",
    )
    commit(
        "R03",
        "Separate exact certificate, unknown and deterministic cache identity",
        [f],
    )
    rng = random.Random(11220261202)
    m = w["seq112_proposal"]["masses"].copy()
    order = []
    while m:
        x = rng.choices(list(m), weights=list(m.values()))[0]
        order.append(x)
        del m[x]
    write(
        D / "MUTATIONS112.json",
        dict(
            order=order,
            seed=11220261202,
            variants={
                "D5": "delta cap4 exact F5 order",
                "E5": "delta all candidates",
                "R5": "E5 exact state memoization",
                "F3": "shallower strong control",
                "F5": "matched full-profile cap4",
                "M5": "previous selective profile control",
            },
        ),
    )
    f = md(
        "R04_CONSTRUCTIONS.md",
        """Construct exact post-forcing predicate without recomputing all windows. First opponent pressure from N_B(r) excluding m, then old residual graph restricted to surviving vertices, then union edges generated by own triple windows containing m not r. For singleton pressure only check forced blocking vertex; for no pressure check all residual vertices; if >=2 opponent threats, reject. D5 cap4 exact order, E5 full coverage with same delta, R5 cache exact E5. New computation actions REUSE, DELTA_CHECK, NN; all modes retain same original root certificates, lock, backup. Weighted proposal order used for generation/benchmark ordering; no policy outcome tuning.""",
    )
    commit(
        "R04",
        "Construct three native computation mutations and matched controls",
        [f, D / "MUTATIONS112.json"],
    )
    f = md(
        "R05_THEORY.md",
        """# Exact forcing continuation delta
Let e'=E\\{m,r}. Initial own winning set empty; m has unique own completion r, so after r, W'_A=empty (B placement blocks only existing A completion, cannot create A completions). Initial W_B empty or blocked at m. Hence W'_B=N_B(r)\\{m}, from exactly the prior unblocked two-empty windows with r; old opponent singletons are removed and no other window can become a singleton. Distinct cells, not multiplicity.
If |W'_B|>=2, A loses within two plies, so this path cannot witness a win3. If singleton, only its cell x can be played; if empty any x in e'. Because W'_A empty, A has <=3-ply win iff exists admissible x with at least two DISTINCT neighbors in new pair graph. Its adjacency is N'_A(x)=(N_A(x) intersect e') union {y: {m,x,y} is an own unblocked triple before m,r and r not in it}. Proof: each remaining two-empty window was either a pair before both moves not containing m,r or a triple containing m not r; reverse direction also holds. The OR of bits deduplicates repeated windows. Check residual old forks first, then accumulate only new edges incident to admissible x and stop as soon as degree>=2. Exactly equals full profile reconstruction for every eligible forced pair, including empty remainder. Same immediate, fork, mandatory unique-block loss4 checks and candidate order imply D5=F5 cap4, for fixed valid input; E5 can only add certificates relative to D5/M5, values consistent as game-theoretically sound. Does not claim exhaustive depth5 minimax or same play when more certificates are used.
Work: full profile 88 window visits per candidate, delta uses admissible vertices plus stored triple incidences (one scan of triple list after residual test); asymptotic worst-case not guaranteed cheaper, actual CPU is necessary. For cache deterministic f(key), on exact key hit return f; collision/eviction/miss recompute; concurrent writers with same key have same value. Unknown may be reused for SAME procedure because deterministic, not proof of a global absence. Direct mapped shard lock covers read/write, compute outside lock; duplicate misses permitted. Per-search cache independent from existing TT hash and NN cache. Cache hit cost H, miss additional overhead M, computation cost P, hit fraction h: expected saving h(P-H)-(1-h)M>0 iff h> M/(P-H+M) if P>H. Work unit not elapsed time; measured overhead needed.
Information theory: deterministic map f(s) gives H(f|s)=0; exact retained result offers no new information on repeat, conditional on identical state/mode. Pressure + adjacency integrate constraints jointly rather than sum duplicate window evidence; joint state reduction exact, not IIT Phi. FEP-inspired expected information gain minus cost motivates skipping repeated computation, no literal biological inference. Gibbs proposal weights mutate independently of runtime. Origin110 Bellman optional purchase reused as exact zero-information branch elimination: unknown proof action vs NN still requires calibrated utility, not claimed.
""",
    )
    commit(
        "R05",
        "Derive exact incremental continuation and cache break-even theorem",
        [f, D / "delta112.py"],
    )
    f = md(
        "R06_REVIEW.md",
        """Proof edge cases: legal singleton threat cell differs from m, no immediate opposing win after m by admissibility, opponent newly created threat count via prior pairs removes m; old pair/triple masks use set union, duplicates never falsely imply fork. Terminal child handled before specialized call. Fixed cap equivalence includes failed checks consuming cap; E5 cap49 changes coverage only. R5 full-key collision tested with small cache; unknown stored as procedure result not game label. Thread race yields repeated work, never wrong cache value. Partial identity of evaluator not needed for proof but required for arena. Wolfram output for simple Boolean count was unevaluated (not proof); independently validate actual identities in Python and Rust.""",
    )
    commit(
        "R06",
        "Adversarial review of proof signs, cap semantics and concurrent reuse",
        [f],
    )
    subprocess.run(
        [sys.executable, str(D / "delta112.py")],
        check=True,
        stdout=(D / "THEORY_CHECK112.json").open("w"),
    )
    f = md(
        "R07_CHECK.md",
        """Run exact small game minimax and direct full profile comparison at caps 0/1/4/49 on all reachable nonterminal 3x3 states and 1600 sampled reachable 7x7 states. Exact count, work, cap-headroom and witnesses recorded. Small game proves only finite tested domain; analytic identity supplies general scope.""",
    )
    commit(
        "R07",
        "Execute exhaustive cap parity and independent full-profile comparisons",
        [f, D / "THEORY_CHECK112.json"],
    )
    # Real prior sampled game positions; exact candidate proof costs, not independent strength.
    ct = C.Counter()
    for f in sorted(RUN111.glob("*/*.jsonl")):
        for l in f.open():
            g = json.loads(l)
            h = [int(t) for t in g["opening_id"].split("_")[1:]]
            a = b = 0
            for i, m in enumerate(h):
                if i % 2 == 0:
                    a |= 1 << m
                else:
                    b |= 1 << m
            for r in g["moves"]:
                v, s = dec(a, b, cap=4)
                u, t = dec(a, b, cap=49)
                assert v == solve(a, b, mode="F5", cap=4)[0]
                assert v is None or u == v
                ct.update(
                    roots=1,
                    D5=int(v is not None),
                    E5=int(u is not None),
                    D5_delta=s["delta"],
                    E5_delta=t["delta"],
                    pressure=t["pressure"],
                    headroom=int(v is None and u is not None),
                )
                a, b = b, a | (1 << r["best"])
        src["inputs"][str(f)] = sha(f)
    write(
        D / "HISTORICAL112.json",
        dict(
            counts=dict(ct),
            sources={str(f): sha(f) for f in sorted(RUN111.glob("*/*.jsonl"))},
            scope="actual past root trajectories; not native leaf population, no new game strength credit",
        ),
    )
    f = md(
        "R08_DECISION.md",
        """Reuse real Origin111 games for exact continuation reachability and cap-headroom diagnosis, no causal intervention or fresh strength credit. Adopt D5 and E5 actual code, R5 cache. If all coverage headroom absent, preserve exact savings; judge R5 by hit rate and measured CPU not merely fewer profiles. N1 pilot separate model, not confirmation. Do not require all research questions as prerequisite for useful code.""",
    )
    commit(
        "R08",
        "Evaluate delta and full forcing coverage on prior actual game roots",
        [f, D / "HISTORICAL112.json"],
    )
    f = md(
        "R09_IMPLEMENTATION.md",
        """Native proof111 module reused; add opponent adjacency and exact delta in modes5/6/7. Flags512/1024/2048 with INTERNAL. Mode5 cap4 exact F5, mode6 full lexical, mode7 identical to mode6 plus per-search lazy cache of 4096 entries (64 shards x64, full key compare) with lock-local lookup, compute outside lock. Record cache hits/misses and delta_checks, pressure rejects, triple work; old telemetry retained, profiles count actual whole scans and states counts requests incl hits. Root exact policy unchanged. No changed rules. Tests compare delta to full reference and old F5 native serial receipts; R5 vs E5 exact same deterministic outputs. No all-games equivalence in parallel due thread scheduling.""",
    )
    commit(
        "R09", "Map exact graph delta and memoization to native engine contract", [f]
    )
    f = md(
        "R10_HANDOFF.md",
        """Theory completed scoped R1–R10. C1–C10: freeze fresh panels excluding P2 and Origin111 starts, implement RED/GREEN and actual native comparisons, test cache/cap/parallel safety, runtime and prediction diagnostics, durable publication. Separate independent evaluator pilot from established P2. Preserve all original branches. Resource ceiling bounded; no global promotion from small panels.""",
    )
    commit("R10", "Close theory and hand off incremental proof implementation", [f])


if __name__ == "__main__":
    main()
