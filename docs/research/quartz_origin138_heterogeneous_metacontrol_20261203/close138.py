from checkpoint138 import *
import tempfile, collections as C


def verify_stages(n):
    pub = [
        json.loads(l)
        for l in (BACKUP / "PUBLICATION138.jsonl").read_text().splitlines()
    ]
    ledger = [json.loads(l) for l in (D / "STAGES138.jsonl").read_text().splitlines()]
    assert len(pub) == len(ledger) == n
    count = 0
    objects = set()
    for r, s in zip(pub, ledger):
        assert r["stage"] == s["stage"] and r["head"] == r["remote"]
        assert git("rev-parse", r["head"] + "^{tree}") == r["tree"]
        man = BACKUP / r["manifest"]
        assert sha(man) == r["manifest_sha"]
        m = read(man)
        assert m["head"] == r["head"] and m["tree"] == r["tree"]
        for h in set(m["data"].values()):
            if h not in objects:
                assert sha(BACKUP / "objects" / h) == h
                objects.add(h)
        for path, h in s["evidence"].items():
            b = subprocess.check_output(
                ["git", "show", r["head"] + ":" + path], cwd=ROOT
            )
            assert hashlib.sha256(b).hexdigest() == h, (r["stage"], path)
            count += 1
        b = subprocess.check_output(
            [
                "git",
                "show",
                r["head"] + ":" + str((D / "MATHHARNESS138.json").relative_to(ROOT)),
            ],
            cwd=ROOT,
        )
        assert hashlib.sha256(b).hexdigest() == s["weights"]
    latest = pub[-1]
    bundle = BACKUP / latest["bundle"]
    assert sha(bundle) == latest["bundle_sha"]
    subprocess.run(
        ["git", "bundle", "verify", str(bundle)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    assert git("bundle", "list-heads", str(bundle)).split()[0] == latest["head"]
    assert (
        git("rev-parse", "HEAD")
        == git("ls-remote", "origin", "refs/heads/" + BR).split()[0]
        == latest["head"]
    )
    assert len(list(BACKUP.glob("*.bundle"))) == 1
    return dict(
        stages=n,
        source_snapshots=count,
        unique_objects=len(objects),
        head=latest["head"],
        tree=latest["tree"],
        bundle=bundle.name,
        bundle_sha=latest["bundle_sha"],
        manifest=latest["manifest"],
        deduplicated_bundles=sum(len(r["removed"]) for r in pub),
        remote=latest["remote"],
        base=BASE,
    )


def report():
    a = read(D / "AUDIT138.json")
    c = read(D / "SUMMARY_CALIBRATION138.json")
    h = read(D / "SUMMARY_HOLDOUT138.json")
    s = read(D / "SUMMARY_ARENA138.json")
    m = read(D / "MODEL138.json")
    before = verify_stages(19)
    write(D / "READBACK138.json", before)
    counts = a["generic"]
    g = sum(counts[k] for k in ("calibration", "holdout", "arena"))
    n = g + a["x1"]["counts"]["receipts"]
    agg = {
        k: {
            j: sum(v[k][j] for v in h["lanes"].values())
            for j in (
                "evals",
                "visits",
                "cert",
                "work",
                "paid",
                "fresh",
                "hits",
                "regret",
                "cpu",
                "wall",
                "applies",
                "legal_calls",
            )
        }
        for k in ("B", "S", "P", "T", "R", "M")
    }
    games = {
        k: sum(v[k] for v in s["lanes"].values())
        for k in ("games", "terminal", "wins", "draws", "losses", "censored")
    }
    src = [
        ROOT / x
        for x in (
            "src/mcts/hetero138.rs",
            "src/mcts/hetero138_gravity.rs",
            "src/mcts/hetero138_rapfi.rs",
            "src/mcts/proof130_graph133.rs",
            "src/mcts/proof130.rs",
            "src/mcts/mod.rs",
            "src/main.rs",
            "scripts/research/quartz_mutation_harness_v8.py",
        )
    ]
    src += [
        D / x
        for x in (
            "PLAN138.json",
            "ENGINES138.json",
            "DRIFT138.json",
            "THEORY138.json",
            "PRIOR138.json",
            "X1PLAN138.json",
            "MODEL138.json",
            "analyze138.py",
            "audit138.py",
            "run138.py",
            "reference138.py",
            "x1138.py",
            "SUMMARY_CALIBRATION138.json",
            "SUMMARY_HOLDOUT138.json",
            "SUMMARY_ARENA138.json",
            "RUN_CALIBRATION138.json",
            "RUN_HOLDOUT138.json",
            "RUN_ARENA138.json",
            "AUDIT138.json",
        )
    ]
    lim = [
        "All 21 inventoried configurations executed; five native implementation types, six with gravity adapter; Rapfi is an evaluator lane, not another game. No Stockfish/KataGo located on PATH; no claim exhaustive other disks or every external engine.",
        "19 native configs use seeded ShortRollout6; gravity uses same; only Rapfi and X1 are neural evaluator counts. Each contrast same evaluator. No cross-evaluator performance equivalence.",
        "Exact full-history key scoped to fixed initial game/rules. Native verifier independently recomputes proof logic but shares rule implementation. Python reconstructs all serialized memory; TTT exact fact minimax and external C4 exact root values independent. No independent full chess/Go rules certification.",
        "Candidate set and root panels fixed; calibration and holdout collected before fit; selector only uses calibration. Exact score coefficients chosen at analysis time; not preregistered or measured CPU exchange rates. Holdout therefore exploratory. Shared interval upper-bound regret on other games not exact WDL.",
        "Opening seeds reused across variants, no claim independent variants or statistically independent positions. Group-balanced nested means, five game families; small cohorts.",
        "84 bounded actual games, 70 nonterminal censored; seven complete color pairs all score .5. No general win rate or noninferiority; no arena strength credit.",
        "Node checks not FLOPs; explicit order-scan edge_reads omits some hint comparisons; measured wall and Rust thread CPU include planner and audit_before snapshot, exclude independent verifier; external Rapfi child-process CPU not measured separately. Concurrent lanes, descriptive timings only.",
        "Generic exact proof only; no empirical N/W injection, no Bayesian calibrated joint WDL posterior, no literal physical entropy or IIT Phi. Z direct root repair passes three old fixtures but no new X1 NN savings. M138 direct memory ablation confirmed fixture only; generic M incremental heldout 4 evaluator calls saved in TTT, not general.",
        "18 related proof13 Rust tests and 5 generic tests, one direct-witness test; full suite not run. Release accessor failure fixed and preserved. Native delegation NOT_RUN. K138 permanent-generation footprint removal, B128 stress, lifetime price learning, P/J and paid reinvestment deferred.",
        "Original A1 P2 >=30% NN/move noninferiority not tested; production default unchanged. Git push research branch only. Dropbox cloud sync not independently verified.",
    ]
    out = dict(
        base=BASE,
        branch=BR,
        counts={
            "generic": g,
            "x1": a["x1"]["counts"]["receipts"],
            "total": n,
            "generic_breakdown": counts,
        },
        theory=read(D / "THEORY138.json"),
        model=m,
        holdout=agg,
        holdout_macro=h["macro"],
        holdout_group=h["group_scores"],
        exact_roots={"calibration": c["exact_roots"], "holdout": h["exact_roots"]},
        arena=games,
        arena_complete_pairs=sum(z["n"] for z in s["complete_pairs"].values()),
        audit=a,
        source_hashes={str(x.relative_to(ROOT)): sha(x) for x in src},
        binary_sha=sha(RUN / "mcts_demo138"),
        limitations=lim,
        status="HETEROGENEOUS_NATIVE_COVERAGE_AND_CAUSAL_FIXTURE_VERIFIED_NO_POLICY_PROMOTION",
    )
    write(D / "REPORT138.json", out)
    txt = f"""# Origin138 heterogeneous metacontrol

R1-R10 / C1-C10 executed. Prior repo anchors and evidence hashes in DRIFT138 / PRIOR138. Generic proof layer separate from ordinary PUCT; exact typed full-history information within fixed game rules, never empirical N/W injection. Exact interval and partial-branch lemma, Bayesian VOI vs epistemic contraction, game-balanced weighting. Finite checks {out["theory"]}.

All 19 native configs plus gravity Connect4 adapter and real Rapfi NNUE lane completed calibration, holdout and bounded arena (21/21 each). Five game families nested by variant and opening seed. 162 calibration roots, 244 holdout roots; 3938 generic receipts, 323 X1 independent receipts, total {n}. TTT 437 Python exact fact checks (including repeated resident facts); 26 independent exact root labels (13 TTT/13 C4), 156 primary candidate receipts agree with valid bounds and certificate optimality; C4 actual external solver and book hashes recorded. All six arms choose optimal WDL on 16 holdout exact-oracle roots. Other root quality is shared bound surrogate. No independent full chess or Go legality model.

Generic S/P/T/R/M compared against B at fixed visit caps and same evaluator; 244 holdout root totals {agg}. Only Rapfi is NNUE, its holdout calls 156 all arms. M incremental memory saved four TTT evaluator calls on 118 later roots; ordinary R alias S. Macro scores {h["macro"]}; raw calibration M, crossfit {m["crossfit"]}, frozen B (no promotion). Coefficients selected in analysis, holdout collected before fit, so exploratory; no calibration or fixture strength credit. P reduced paid node checks 22375 -> T 3175 but CPU overhead still negative vs B.

Z repairs direct root child witness at need1/depth0/headroom==base. Three old fixtures NN30/65/33->5 all; previous T137 missed third. New X1 12 families /24 roots all arms NN504 and same continuation WDL sum8; Z paid7/logical8 vs N0. Direct memory ablation with ALL second purchases disabled: first NN33, source paid2/logical3; second retain5 vs reset/all9, probe/nonprobe7, drop1 7, drop2 6, all same certified move23. This isolates direct memory effect within fixture, not net economic superiority in independent games.

Actual diagnostic T vs B arena {games}, complete pairs {out["arena_complete_pairs"]} all score .5. Censored outcomes not scored, no arena strength credit. No universal NN benefit or A1 P2 result. MathHarness v8 {a["credited_events"]} typed updates / {a["credited_blocks"]} blocks, five group means per generic update, twelve X1 family blocks; R alias skipped, M vs reset incremental not double-counted. Before {a["weight_before"]}; after {a["weight_after"]}. Historical bank 16384 unchanged. Weights are proposal masses, not probabilities.

Actual RED/GREEN, release repair from test-only board accessor, 18 related proof13 tests, 5 generic tests, 1 direct-witness test, optimized release build; v8 sign/replay/conflict/censoring checks passed. Existing warnings retained. C10 publication and isolated restore in external FINAL_READBACK138.json. No default promotion.
"""
    txt += "\n## Limitations\n" + "\n".join("- " + z for z in lim) + "\n"
    nextdoc = """# Origin139 next wave: low-cost portable decision value, stratified actual games

G139 primary: eliminate observed-tree scan overhead via changed-frontier incremental notifications or compact indices, and amortize prequery decision cost. Preserve exact typed history proof, immutable rule identity, no N/W injection. Compare B/S/R/M and a lazy notification arm, actual total thread+child CPU, legal checks and bytes; B128 stress with matched semantics. Predeclare prices from measured cost before new panel; retain failures. Do not promote solely on reduced evaluator count.

V139: use the three old successful X1 fixtures and the 137/138 negatives as regression only. Learn cheap conditional proof success and downstream avoided work on new families; separate direct root and pivotal descendant target, use no-buy, M0300, Z and equal budget B; actual Rapfi NNUE and non-Gomoku independent evaluators where available. In high branch chess/Go consider proof-free approximate belief and calibration rather than forcing a full exact scan. Distinguish epistemic gain and decision-relevant mutual information; do not call support width entropy of a calibrated posterior.

M139: direct ablation 138 established no second purchase confounding, but net source cost remains. Introduce bounded lifetime retention price and marginal reuse, compare on-policy actual games; exact per-key/group interventions and joint overlap, not IIT Phi. Retain ordinary search fact baseline.

H139: retain all 21 inventoried lanes with five-family macro weighting; new independent seeds and predeclared stratification (opening, tactical/mid, near-terminal) using legal native trajectories. Extend full games with per-game move/time caps and explicit censored status; compare terminal paired scores only with censoring accounted, no post-hoc selection. Freeze policy before collecting heldout data, preserve direct independent TTT/C4 oracle. If compatible chess/Go neural evaluators or external binaries actually available, inventory and lock identities before adding, no heuristic stand-in. Original P1-P4 and A1 >=30% NN/move noninferiority separate. No forced proof or default promotion.
"""
    commit(
        "C10",
        "Close heterogeneous evaluation, audit and next research contracts",
        [
            D / "close138.py",
            D / "REPORT138.json",
            md("REPORT138.md", txt),
            D / "READBACK138.json",
            md("NEXT138.md", nextdoc),
        ],
    )


def final():
    r = verify_stages(20)
    bundle = BACKUP / r["bundle"]
    with tempfile.TemporaryDirectory(prefix="quartz138-readback-") as td:
        subprocess.run(["git", "init", "--bare", td], check=True, capture_output=True)
        subprocess.run(
            [
                "git",
                "-C",
                td,
                "fetch",
                "--depth=1",
                "--no-tags",
                str(ROOT),
                BASE + ":refs/heads/base",
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", td, "bundle", "verify", str(bundle)],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", td, "bundle", "unbundle", str(bundle)],
            check=True,
            capture_output=True,
        )
        head = subprocess.check_output(
            ["git", "-C", td, "rev-parse", r["head"] + "^{tree}"], text=True
        ).strip()
        assert head == r["tree"]
        for path, h in read(D / "REPORT138.json")["source_hashes"].items():
            b = subprocess.check_output(
                ["git", "-C", td, "show", r["head"] + ":" + path]
            )
            assert hashlib.sha256(b).hexdigest() == h
    r["isolated_delta_restore"] = "VERIFIED_FROM_SHALLOW_BASE"
    assert not git("status", "--porcelain")
    write(BACKUP / "FINAL_READBACK138.json", r)
    print(json.dumps(r, indent=2), flush=True)


if __name__ == "__main__":
    report()
    final()
