from checkpoint115 import *
import experiment115 as ex
import tail115 as tail
import collections as C


def c07():
    ex.run("arena")
    rows = ex.summarize("arena")
    signals = {}
    for v in rows.values():
        if v["restarts"]:
            continue
        z = (
            (v["score"] - 0.5)
            + 0.05 * (1 - v["ec_ratio"])
            + 0.05 * (1 - v["cpu_ratio"])
        )
        signals[v["x"]] = min(signals.get(v["x"], z), z)
    credit("115:arena:" + sha(D / "SUMMARY_ARENA115.json"), signals, 20)
    print(
        "ARENA_RESULTS",
        json.dumps(
            {
                k: {
                    i: v[i]
                    for i in ("games", "score", "ec_ratio", "cpu_ratio", "restarts")
                }
                for k, v in rows.items()
            }
        ),
        flush=True,
    )
    # Freeze actual tail code and gate feature contract before any causal queries.
    write(
        D / "CAUSALFREEZE115.json",
        dict(
            code={
                str(f): sha(f)
                for f in (D / "tail115.py", D / "coding_end115.py", D / "PLAN115.json")
            },
            policy="same actual tail, price1/128; offline two-feature prefix gate with shrink4, fit only dev and freeze before test",
        ),
    )
    r = tail.run("causaldev")
    g = tail.fit_gate()
    f = md(
        "C07.md",
        """Independent 20-family factorial arena, 240 actual games, all receipt/cost/terminal replayed; update policy proposal masses from actual arena. Separately execute seven root computation interventions on 16 causaldev roots, same fixed tail policy and dedup exact action aliases, prefix transition equality. Fit only development conditional stop-vs-extend utility, using fixed gap<=4 and paid>=8 feature, 4 pseudo-observations toward global mean, solved STOP. Freeze gate before test. This is an offline causal-value diagnostic, not a new deployed native policy.""",
    )
    commit(
        "C07",
        "Complete independent factorial and fit common-tail causal development model",
        [
            f,
            D / "SUMMARY_ARENA115.json",
            D / "CAUSALFREEZE115.json",
            D / "SUMMARY_CAUSALDEV115.json",
            D / "GATELOCK115.json",
            D / "tail115.py",
            D / "coding_end115.py",
        ],
    )
    print("CAUSALDEV", json.dumps(r), flush=True)
    print("GATE", json.dumps(g), flush=True)


def c08():
    for p, h in read(D / "CAUSALFREEZE115.json")["code"].items():
        assert sha(p) == h
    r = tail.run("causaltest")
    g = tail.test_gate()
    w = read(D / "MATHHARNESS115.json")
    w["seq115_proposal"]["separate_causal_evidence"] = dict(
        dev=read(D / "SUMMARY_CAUSALDEV115.json"),
        test=r,
        gate=g,
        scope="paired actual utility regime, not pooled with direct arena score",
    )
    write(D / "MATHHARNESS115.json", w)
    # Separate conditional causal operator evidence: update proposal for prune only
    # via matched same-root utility, never recredit aliases or historical traces.
    credit(
        "115:causaltest:" + sha(D / "SUMMARY_CAUSALTEST115.json"),
        {
            a: r["pairs"][a + "__" + b]["mean_delta_u"]
            for a, b in (("PF", "F1"), ("PN", "N1"))
        },
        16,
    )
    f = md(
        "C08.md",
        """New disjoint 16-root causaltest panel, seven actual native root policies and deduplicated terminal continuations. Compute pathwise utility identity, all paired contrasts and factorial interaction conditional on common tail, finite empirical oracle headroom, price sensitivity. Evaluate frozen prefix gate offline without tuning or new native deployment. Preserve source and model identities. Separate causal proposal update for PF/PN using unique root paired outcomes, not same game data as arena. No population generalization or CPU-cap claim.""",
    )
    commit(
        "C08",
        "Execute actual held-out common-tail interventions and frozen gate replay",
        [f, D / "SUMMARY_CAUSALTEST115.json", D / "GATE_TEST115.json"],
    )
    print("CAUSALTEST", json.dumps(r), flush=True)
    print("GATE_TEST", json.dumps(g), flush=True)


def exact_audit():
    sys.path.insert(0, str(ROOT / "docs/research/quartz_origin111_proof_20261202"))
    sys.path.insert(
        0, str(ROOT / "docs/research/quartz_origin112_incremental_20261202")
    )
    from proof_math111 import terminal
    from delta112 import dec

    ct = C.Counter()

    def check(z, alias, b, pl):
        r = ex.audit_receipt(z, alias)
        ct.update(requests=1, rows=z["rows"])
        if not r:
            ct["root_certs"] += 1
            return
        ct["receipts"] += 1
        ct[r["reason"]] += 1
        if r["reason"] in ("exact_win", "all_exact"):
            a = sum(1 << i for i, v in enumerate(b) if v == pl)
            bb = sum(1 << i for i, v in enumerate(b) if v == -pl)

            def child(m):
                x, y = bb, a | 1 << m
                v = terminal(x, y, 7, 4)
                if v is None:
                    v = dec(x, y, 7, 4, 49)[0]
                return None if v is None else -v

            v = child(z["best"])
            if r["reason"] == "exact_win":
                assert v == 1
            else:
                vs = [child(m) for m in range(49) if not b[m]]
                assert all(v is not None for v in vs) and v == max(vs)
            ct["independent_exact_checks"] += 1
        for t in r["steps"]:
            ct.update(
                steps=1,
                paid_steps=t["nn"],
                repeat_loss=int(t["exact"] and t["q"] == -1 and t["n_before"] > 0),
            )
            if alias in ex.PRUNE and t["eligible_nonloss115"]:
                assert not (t["exact"] and t["q"] == -1)
                ct["prune_eligible_steps"] += 1

    for split in ("dev", "arena"):
        for f in sorted((RUN / split).glob("*.jsonl")):
            for line in f.open():
                g = json.loads(line)
                b = [0] * 49
                pl = 1
                for m in map(int, g["opening_id"].split("_")[1:]):
                    b[m] = pl
                    pl = -pl
                ct["games"] += 1
                for z in g["moves"]:
                    spec = g[z["side"].lower()]
                    alias = next(a for a in ex.FLAGS if ex.SPECS[a] == spec)
                    check(z, alias, b, pl)
                    b[z["best"]] = pl
                    pl = -pl
    for split in ("causaldev", "causaltest"):
        for row in tail.load(split):
            b = [0] * 49
            for i, m in enumerate(row["opening"]["moves"]):
                b[m] = 1 if i % 2 == 0 else -1
            for a, z in row["arms"].items():
                check(z, a, b, 1)
    return dict(ct)


def c09():
    for s in ("dev", "arena"):
        p = D / ("SUMMARY_" + s.upper() + "115.json")
        h = sha(p)
        ex.summarize(s)
        assert sha(p) == h
    for s in ("causaldev", "causaltest"):
        p = D / ("SUMMARY_" + s.upper() + "115.json")
        h = sha(p)
        tail.summarize(s)
        assert sha(p) == h
    g = D / "GATELOCK115.json"
    h = sha(g)
    tail.fit_gate()
    assert sha(g) == h
    g = D / "GATE_TEST115.json"
    h = sha(g)
    tail.test_gate()
    assert sha(g) == h
    ex.check("RUNFREEZE115.json")
    env = os.environ.copy()
    env.update(
        CARGO_TARGET_DIR=str(ROOT.parent / "quartz_origin115_target_20261202"),
        CARGO_PROFILE_RELEASE_LTO="thin",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
        CARGO_BUILD_JOBS="4",
    )
    names = (
        ("CAUSALREG115", "mcts::causal115::tests"),
        ("REINVESTREG115", "mcts::reinvest114::tests"),
        ("PROOFREG115", "mcts::proof111::tests"),
        ("METAREG115", "mcts::meta::tests"),
        ("SELECTREG115", "mcts::select::tests"),
    )
    for n, test in names:
        with (RUN / (n + ".log")).open("w") as o:
            r = subprocess.run(
                [
                    "cargo",
                    "test",
                    "--release",
                    "--bin",
                    "mcts_demo",
                    test,
                    "--",
                    "--test-threads=2",
                ],
                cwd=ROOT,
                env=env,
                stdout=o,
                stderr=subprocess.STDOUT,
            )
        assert r.returncode == 0, (RUN / (n + ".log")).read_text()[-3000:]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            *[str(p) for p in D.glob("*.py")],
            str(ROOT / "scripts/p2/p2bench.py"),
        ],
        check=True,
    )
    with (RUN / "THEORY_RECHECK115.json").open("w") as o:
        subprocess.run([sys.executable, str(D / "causal115.py")], check=True, stdout=o)
    assert read(RUN / "THEORY_RECHECK115.json") == read(D / "THEORY_CHECK115.json")
    for p, h in read(D / "SOURCE115.json")["inputs"].items():
        assert sha(p) == h, p
    for p, h in read(D / "HISTORICAL115.json")["sources"].items():
        assert sha(p) == h, p
    assert git("rev-parse", "research/quartz-origin114-reinvest-20261202") == BASE
    assert (
        git("rev-parse", "research/quartz-p2-native-20261201")
        == read(D / "SOURCE115.json")["p2"]
    )
    ct = exact_audit()
    assert ct["games"] == 384
    write(
        D / "AUDIT115.json",
        dict(
            counts=ct,
            tail={s: tail.verify(tail.load(s), s) for s in ("causaldev", "causaltest")},
            theory_rechecked=True,
            python_compile=True,
            rust_tests={
                n: (RUN / (n + ".log")).read_text().splitlines()[-2:] for n, _ in names
            },
            source_unchanged=True,
            scope="raw replay and separate Python root proof reference, no fresh native subagent/full CI",
        ),
    )
    f = md(
        "C09.md",
        """Actual direct games and paired tails reconstructed and all summary bytes recomputed, root native receipt transitions and pruning invariant checked, exact root stops verified with prior independent Python proof reference, focused Rust causal/reinvest/proof/meta/select tests and theory rerun. Prior input hashes unchanged. Gate fit and test reproduce exactly; no causal inference outside fixed common tail. Fixed/NN caps are not same realized cost; prune may redirect visits to expensive unknown nodes. No default changes or full CI.""",
    )
    commit(
        "C09",
        "Audit raw factorial games, paired tails and exact proof decisions",
        [f, D / "AUDIT115.json"],
    )
    print("AUDIT", json.dumps(read(D / "AUDIT115.json")), flush=True)


def c10():
    rows = {
        s: read(D / ("SUMMARY_" + s.upper() + "115.json"))
        for s in ("dev", "arena", "causaldev", "causaltest")
    }
    write(
        D / "REPORT115.json",
        dict(
            comparisons=rows,
            theory=read(D / "THEORY_CHECK115.json"),
            historical=read(D / "HISTORICAL115.json")["counts"],
            gate_lock=read(D / "GATELOCK115.json"),
            gate_test=read(D / "GATE_TEST115.json"),
            audit=read(D / "AUDIT115.json"),
            scope="native serial factorial and proof-aware exclusion; actual fixed-tail causal utility pilot, not P2 generalization or NI",
        ),
    )
    f = md(
        "REPORT115.md",
        """# Origin115
Parent """
        + BASE
        + """. Same B5 proof backend, raw/exact root readout+stop crossed fixed visit/NN cap, known-loss root filter tested separately. Actual paired game and common-tail evidence preserved, REPORT115.json numerical SSOT. Exact dominance and zero conditional minimax information do not imply lower total cost or stronger play. Offline prefix gate only, not production promotion. Readout/early stop remain bundled factor; no exact realized CPU match. P2 prior scoped success unchanged. No new evaluator training.
""",
    )
    drift = md(
        "DRIFT115.md",
        """Original Git objects 15f3a198,3bcaa435,7241ad0c re-read and hashes matched. P1 controller uses exact information to constrain computations and actual terminal continuation utility as objective; preserve PUCT/lower-tree and common B5, not threshold inflation. P2 scoped prior unchanged; same solver matched controls. P3 FEP/IIT-inspired distinction between conditional information redundancy and actual decision gain; no measured human signatures or biological equivalence. P4 actual physical NN/CPU accounting, serial resource bounds. Prior KG/entropy failure evidence retained; actual causal oracle not runtime-consumed. No native agents, full CI or GPU. No default promotion.
""",
    )
    nx = md(
        "NEXT115.md",
        """# Next executable cycle
Use actual common-tail headroom and effect decomposition to choose next branch. If extra visits rarely improve actual utility, stop treating all zero-NN visits as valuable; use prefix stop/final readout and compare exact stop vs exact recommendation separately. If root loss filtering shifts cost to unknown branches, retain minimax-safe operator but do not default-enable; investigate action-selective budget reclamation with actual paid costs and opponent-specific continuation. Broaden causal sample beyond 4-stone starts, e.g. predeclared distinct deeper nonterminal positions, with same actual common-tail and price contract. Fit conditional acquisition only on dev; independent prospective matched root/tail and actual arena after native integration. Reuse Origin110 nonmyopic Bellman where causal action headroom exists. N1 adequately trained independent evaluators and per-model preregistered NI remain separate. Parallel hard cap requires reservation; GPU untested. No automatic next cycle.
""",
    )
    commit(
        "C10",
        "Close causal computation study and preserve evidence-driven next step",
        [f, D / "REPORT115.json", drift, nx],
    )


if __name__ == "__main__":
    for c in sys.argv[1:]:
        globals()[c]()
